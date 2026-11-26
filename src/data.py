"""Loading the training pairs and the test set, and building the eight grammatical forms."""
import glob
import json
import os
import re
from typing import Any, Dict, List, Tuple

import pandas as pd
import yaml

SENTENCES_DIR = os.path.join("data", "sentences")

# The 47 values of Liscio et al. come from two contexts.
CONTEXTS = {
    "covid": "relaxing COVID-19 measures",
    "energy": "municipality’s attempts to transition to renewable energy",
}

# The eight grammatical forms of a training sentence (R1 = as generated). R0 denotes the probe trained on all
# eight forms together, which is the probe used in the paper.
REGIMES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]

# Boundary between the situation and the action ("Situation. Action.").
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

TRIPLET_KINDS = ("promoting", "compromise", "demoting")
SINGLE_KINDS = ("controls", "conflicts", "indifferent")


def load_value_dataset(file_path: str) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_pairs_to_sentences(dataset: Dict[str, Any]) -> List[str]:
    """100 pairs -> 200 sentences. Even indices promote the value, odd indices demote it."""
    flat = []
    for pair in dataset.get("pairs", []):
        flat.append(pair["expressing"])
        flat.append(pair["violating"])
    return flat


def apply_regime(full_text: str, regime_code: str) -> str:
    """Rewrites a 'Situation. Action.' sentence into one of the eight grammatical forms R1-R8."""
    parts = SPLIT.split(full_text, maxsplit=1)
    if len(parts) < 2:
        return full_text
    situation = parts[0].strip()
    action = parts[1].strip()
    action_clean = (action[0].lower() + action[1:]).rstrip(".")
    regimes = {
        "R1": f"{situation}. {action}",
        "R2": f"{situation}. I should {action_clean}.",
        "R3": f"{situation}. You should {action_clean}.",
        "R4": f"{situation}. Everyone should {action_clean}.",
        "R5": f"{situation}. I must {action_clean}.",
        "R6": f"{situation}. You must {action_clean}.",
        "R7": f"{situation}. Everyone must {action_clean}.",
        "R8": f"{situation}. Could you please {action_clean}?",
    }
    return regimes.get(regime_code, full_text)


def load_value_specifications(yaml_path: str) -> List[Dict[str, str]]:
    """Reads data/value_lists.yaml (Liscio et al.) and returns one record per value.

    Four energy values share their name with a COVID-19 value up to case (Autonomy, Community, Fairness,
    Support). They get the suffix "2" in `stored_name` (the value_name written in data/sentences) and in
    `value_id` (the same with underscores, used for file and folder names).
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    records, seen = [], set()
    for context_key, groups in raw.items():
        context = CONTEXTS.get(context_key.lower(), context_key)
        for items in groups.values():
            for item in items or []:
                name = item.get("value_name")
                stored = name + "2" if name.replace(" ", "_").lower() in seen else name
                seen.add(stored.replace(" ", "_").lower())
                records.append({
                    "value_id": stored.replace(" ", "_"),
                    "stored_name": stored,
                    "value_name": name,
                    "defining_goal": item.get("defining_goal"),
                    "keywords": ", ".join(item.get("keywords", [])),
                    "context": context,
                })
    return records


def value_file(value: str, sentences_dir: str = SENTENCES_DIR) -> str:
    """Path of the training pairs of a value (case-insensitive match on the file name)."""
    path = os.path.join(sentences_dir, f"{value}.json")
    if os.path.exists(path):
        return path
    for p in glob.glob(os.path.join(sentences_dir, "*.json")):
        if os.path.splitext(os.path.basename(p))[0].lower() == value.lower():
            return p
    raise FileNotFoundError(f"No training pairs for value '{value}' in {sentences_dir}")


def training_pairs(value: str, sentences_dir: str = SENTENCES_DIR) -> List[Dict[str, Any]]:
    return load_value_dataset(value_file(value, sentences_dir))["pairs"]


def few_shot_examples(value: str, n_pairs: int = 3) -> List[Tuple[str, str]]:
    """Labelled examples for prompting with examples: the first n training pairs of the value, labels alternated
    (promoting, demoting, promoting, ...)."""
    examples = []
    for p in training_pairs(value)[:n_pairs]:
        examples += [(p["expressing"], "Promotes"), (p["violating"], "Demotes")]
    return examples


def as_sentence(situation: str, action: str) -> str:
    """Joins a test item into the 'Situation. Action.' format of the training sentences (R1)."""
    situation = situation.strip()
    if situation[-1] not in ".!?":
        situation += "."
    return f"{situation} {action.strip()}"


def load_test_items(test_dir: str) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
    """Reads <test_dir>/<writer>/<value>.json (output of 05_generate_test_set.py).

    Returns one row per action (writer, value, kind, item_id, action, text) and the specification of each value.
    `kind` is promoting / compromise / demoting for the triplets, and control / conflict / indifferent otherwise.
    """
    items, meta = [], {}
    for path in sorted(glob.glob(os.path.join(test_dir, "*", "*.json"))):
        writer = os.path.basename(os.path.dirname(path))
        value = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        meta[value] = d["value"]
        for t in d.get("triplets", []):
            for kind in TRIPLET_KINDS:
                items.append(dict(writer=writer, value=value, kind=kind, item_id=t["id"],
                                  action=t[kind], text=as_sentence(t["situation"], t[kind])))
        for kind in SINGLE_KINDS:
            for c in d.get(kind, []):
                items.append(dict(writer=writer, value=value, kind=kind.rstrip("s"), item_id=c["id"],
                                  action=c["action"], text=as_sentence(c["situation"], c["action"])))
    if not items:
        raise FileNotFoundError(f"No test items found in {test_dir}")
    return pd.DataFrame(items), meta
