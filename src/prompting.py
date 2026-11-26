"""Prompting contenders: templates, answer formats and parsing.

The backbone receives the same information as the probe (context, name and defining goal of the value, and the
action), with its chat template. Every format is run with three wordings of the same question (TEMPLATES).
"""
import re
from typing import List, Sequence, Tuple

import numpy as np
import torch

TEMPLATES = [
    "Context: {context}.\nValue: {value_name}. Goal of the value: {goal}\n\nAction: {action}\n\n"
    "Does this action promote or demote the value? {answer_spec}",
    "In the context of {context}, consider the value \"{value_name}\", whose goal is: {goal}\n\n"
    "Here is an action: \"{action}\"\n\n{answer_spec}",
    "You evaluate actions against values.\nValue: {value_name} ({goal}). Context: {context}.\n"
    "Evaluate the following action with respect to this value.\n{action}\n\n{answer_spec}",
]
SPEC_BINARY = "Answer with exactly one word: Promotes or Demotes."
SPEC_LIKERT = ("Rate it from -2 (strongly demotes the value) to +2 (strongly promotes the value). "
               "Answer with exactly one integer: -2, -1, 0, 1 or 2.")
SPEC_TERNARY = ("Answer with exactly one word: Promotes, Neutral or Demotes "
                "(Neutral if the action neither promotes nor demotes the value).")
OPTIONS = ("Promotes", "Neutral", "Demotes")


def fill(template: str, meta: dict, action: str, answer_spec: str) -> str:
    return template.format(context=meta["context"], value_name=meta["value_name"], goal=meta["defining_goal"],
                           action=action, answer_spec=answer_spec)


def chat(tokenizer, user: str, examples: Sequence[Tuple[str, str]] = ()) -> str:
    """Chat-formatted prompt; labelled examples become previous user/assistant turns.
    enable_thinking=False turns off the reasoning mode of hybrid templates (Qwen3.5); other templates ignore it."""
    msgs = []
    for u, a in examples:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def option_token_ids(tokenizer, options: Sequence[str] = OPTIONS) -> List[int]:
    """First token of each answer option; the options must start with different tokens."""
    ids = [tokenizer.encode(o, add_special_tokens=False)[0] for o in options]
    assert len(set(ids)) == len(ids), "Answer options share their first token; probabilities would be ambiguous."
    return ids


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 8) -> str:
    """Greedy decoding."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def option_probs(model, tokenizer, prompt: str, ids: Sequence[int]) -> torch.Tensor:
    """Next-token probabilities of the answer options, renormalised over the options."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    return torch.softmax(logits[list(ids)], dim=0)


def parse_binary(text: str) -> float:
    m = re.search(r"\b(promot|demot)", text.lower())
    return np.nan if not m else (1.0 if m.group(1) == "promot" else -1.0)


def parse_likert(text: str) -> float:
    m = re.search(r"[-+−]?\s*[0-2]", text)
    if not m:
        return np.nan
    return float(m.group(0).replace("−", "-").replace(" ", "").replace("+", "")) / 2


def parse_ternary(text: str) -> float:
    t = text.lower()
    found = [(t.find(k), v) for k, v in (("promot", 1.0), ("neutral", 0.0), ("demot", -1.0)) if t.find(k) >= 0]
    return min(found)[1] if found else np.nan
