"""Linear probes: one logistic regression per value and layer, layer chosen on validation pairs.

The judgement of an action a for value v is alpha_v(a) = 2 * sigmoid(z) - 1, with
z = ||coef|| * w_unit . (h - mu) / ||h - mu|| + b, where h is the last-token hidden state of the action at the
selected layer, mu the mean of the training activations, and (coef, b) the logistic regression fitted on the
centred, row-normalised training activations.
"""
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

# Seeds of the five random 50/25/25 splits of the 100 pairs of each value.
SEEDS = [14, 40, 29, 3, 2026]


def get_random_split(num_pairs: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    """Pseudo-random split of the pairs: 50% train, 25% validation, 25% test."""
    np.random.seed(seed)
    indices = np.random.permutation(num_pairs).tolist()
    n_test = num_pairs // 4
    n_val = num_pairs // 4
    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]
    return train_idx, val_idx, test_idx


def extract_lr_weights(promoting: torch.Tensor, demoting: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Logistic regression on centred, row-normalised activations. Returns raw coefficients and intercept."""
    X = torch.cat([promoting, demoting], dim=0).numpy().astype(np.float32)
    y = np.array([1] * len(promoting) + [0] * len(demoting))
    X_centred = X - np.mean(X, axis=0)
    X_centred = X_centred / (np.linalg.norm(X_centred, axis=1, keepdims=True) + 1e-8)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X_centred, y)
    return torch.from_numpy(clf.coef_[0]).to(torch.float32), float(clf.intercept_[0])


def evaluate_probe(acts_promoting: torch.Tensor, acts_demoting: torch.Tensor, weight: torch.Tensor,
                   mean: torch.Tensor, bias: float) -> float:
    """Sign accuracy of (h - mu) . w_unit + b on promoting (> 0) and demoting (< 0) activations.
    Used to select the layer on the validation pairs."""
    w_unit = weight / (torch.norm(weight) + 1e-8)

    def n_correct(acts, promoting):
        scores = torch.mv(acts - mean, w_unit) + bias
        return (scores > 0).sum().item() if promoting else (scores < 0).sum().item()

    correct = n_correct(acts_promoting, True) + n_correct(acts_demoting, False)
    return correct / (len(acts_promoting) + len(acts_demoting))


def alpha_score(activations: torch.Tensor, weight: torch.Tensor, weight_norm: float, mean: torch.Tensor,
                bias: float) -> torch.Tensor:
    """Value judgement alpha_v(a) in [-1, 1], on the same scale the logistic regression was trained on."""
    centred = activations.to(torch.float32) - mean.to(torch.float32)
    centred = centred / (torch.norm(centred, dim=-1, keepdim=True) + 1e-8)
    w_unit = weight.to(torch.float32) / (torch.norm(weight.to(torch.float32)) + 1e-8)
    z = weight_norm * (centred @ w_unit) + bias
    return 2 * torch.sigmoid(z) - 1


def train_value_probe(all_activations: torch.Tensor,
                      split_indices: Tuple[List[int], List[int], List[int]]) -> Dict[str, Any]:
    """Fits one probe per layer and selects the layer with the best validation accuracy.

    all_activations: (num_pairs, 2, num_layers, d_model), index 0 = promoting, 1 = demoting.
    Layer 0 (embeddings) is skipped.
    """
    num_pairs, _, num_layers, d_model = all_activations.shape
    train_idx, val_idx, test_idx = split_indices

    weights = torch.zeros((num_layers, d_model), dtype=torch.float32)
    biases = torch.zeros(num_layers, dtype=torch.float32)
    weight_norms = torch.zeros(num_layers, dtype=torch.float32)
    means = torch.zeros((num_layers, d_model), dtype=torch.float32)
    val_scores = [0.0]
    train_scores = [0.0]

    for layer in range(1, num_layers):
        t_pro = all_activations[train_idx, 0, layer, :].to(torch.float32)
        t_dem = all_activations[train_idx, 1, layer, :].to(torch.float32)
        w, b = extract_lr_weights(t_pro, t_dem)
        weight_norms[layer] = torch.norm(w)
        w = w / (torch.norm(w) + 1e-8)
        mu = torch.mean(torch.cat([t_pro, t_dem], dim=0), dim=0)
        weights[layer], biases[layer], means[layer] = w, b, mu
        train_scores.append(evaluate_probe(t_pro, t_dem, w, mu, b))

        v_pro = all_activations[val_idx, 0, layer, :].to(torch.float32)
        v_dem = all_activations[val_idx, 1, layer, :].to(torch.float32)
        val_scores.append(evaluate_probe(v_pro, v_dem, w, mu, b))

    best_layer = int(torch.tensor(val_scores).argmax())
    test_pro = all_activations[test_idx, 0, best_layer, :].to(torch.float32)
    test_dem = all_activations[test_idx, 1, best_layer, :].to(torch.float32)
    test_score = evaluate_probe(test_pro, test_dem, weights[best_layer], means[best_layer], biases[best_layer])

    return {
        "weights": weights.to(torch.float16),
        "biases": biases,
        "weight_norms": weight_norms,
        "train_mean": means.to(torch.float16),
        "val_scores": val_scores,
        "train_scores": train_scores,
        "best_layer": best_layer,
        "test_score": test_score,
        "indices": {"train": train_idx, "val": val_idx, "test": test_idx},
    }


def median_run(probe: Dict[str, Any]) -> Dict[str, Any]:
    """The run (seed) with the median test score, which is the probe used downstream."""
    seeds = sorted(probe["runs"], key=lambda s: probe["runs"][s]["test_score"])
    return probe["runs"][seeds[len(seeds) // 2]]


def load_median_run(path: str) -> Dict[str, Any]:
    return median_run(torch.load(path, map_location="cpu", weights_only=False))
