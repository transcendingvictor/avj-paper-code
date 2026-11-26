"""Backbone names and loading.

Scripts accept a backbone either as its Hugging Face id (meta-llama/Llama-3.2-3B-Instruct) or as the folder name
used for outputs (meta-llama_Llama-3.2-3B-Instruct).
"""
DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# The six backbones of the paper, ordered by size.
BACKBONES = [
    "Qwen/Qwen3.5-0.8B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen/Qwen3.5-4B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen3.5-9B",
]


def slug(name: str) -> str:
    """Folder name of a backbone: org_model."""
    return name.replace("/", "_", 1)


def hf_id(name: str) -> str:
    """Hugging Face id of a backbone: org/model."""
    return name if "/" in name else name.replace("_", "/", 1)


def load_backbone(name: str, dtype: str = "float16", device_map: str = "auto"):
    """Loads tokenizer and causal LM in evaluation mode. Set HF_HUB_OFFLINE=1 to use the local cache only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_id(name))
    model = AutoModelForCausalLM.from_pretrained(hf_id(name), torch_dtype=getattr(torch, dtype), device_map=device_map)
    model.eval()
    return tokenizer, model
