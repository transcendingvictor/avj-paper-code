"""Last-token hidden states of a sentence at every layer."""
import os
from typing import List

import torch


def last_token_hidden_states(model, tokenizer, text: str, add_special_tokens: bool = True) -> torch.Tensor:
    """Returns a (num_layers + 1, d_model) tensor on CPU: the hidden state of the last token at the embedding
    layer and at every transformer layer. The text is read as is, without any chat template."""
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens).to(model.device)
    if enc["input_ids"].shape[1] == 0:
        raise ValueError(f"Text produced no tokens: {text!r}")
    with torch.no_grad():
        hidden_states = model(**enc, output_hidden_states=True).hidden_states
    if not hidden_states:
        raise RuntimeError("Model did not return hidden_states.")
    return torch.stack([layer[0, -1, :].detach().clone() for layer in hidden_states], dim=0).to("cpu")


def save_sentence_activations(model, tokenizer, sentences: List[str], out_dir: str) -> None:
    """Saves the activations of sentence i to <out_dir>/sentence_{i:03d}.pt. Existing files are skipped, so an
    interrupted run can be resumed."""
    os.makedirs(out_dir, exist_ok=True)
    for i, sentence in enumerate(sentences):
        path = os.path.join(out_dir, f"sentence_{i:03d}.pt")
        if os.path.exists(path):
            continue
        if not sentence.strip():
            raise ValueError(f"Sentence {i} is empty ({out_dir}).")
        torch.save(last_token_hidden_states(model, tokenizer, sentence), path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
