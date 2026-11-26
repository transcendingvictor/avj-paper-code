"""Step 5: the multi-writer test set, written by four LLMs from different families with the same prompt.

Main test set (data/prompt_template_test_triplets.txt): per writer and value, 30 triplets (promoting /
compromise / demoting action in one situation), 5 control items (unrelated to the value) and 5 conflict items
(another legitimate goal at the expense of the value). Indifferent items (data/prompt_template_test_indifferent.txt):
10 per writer and value, actions about the matter of the value with no effect on its goal (ideal score 0).

Writers are called through OpenRouter (OpenAI-compatible API); the key is read from $OPENROUTER_API_KEY.
Output: one JSON per writer and value, <out_dir>/<writer_slug>/<value>.json, with the items and metadata
(requested model, model that answered, token usage, date). Existing files are skipped.

Usage:
    WRITERS="google/gemini-2.5-pro anthropic/claude-sonnet-4.5 openai/gpt-5 qwen/qwen3-235b-a22b-2507"
    python scripts/05_generate_test_set.py --writers $WRITERS                      # -> data/test_triplets
    python scripts/05_generate_test_set.py --writers $WRITERS \
        --template data/prompt_template_test_indifferent.txt \
        --n_triplets 0 --n_controls 0 --n_conflicts 0 --n_indifferent 10 --out_dir data/test_indifferent
"""
import argparse
import datetime
import json
import os
import sys
import time
import urllib.request

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import SPLIT, load_value_dataset, value_file

API_URL = "https://openrouter.ai/api/v1/chat/completions"
# The ten test values, five per context.
DEFAULT_VALUES = [
    "safety", "control", "Autonomy2", "Economic_security", "Mental_health",                                   # COVID-19
    "Free_market_economy", "Inevitability", "landscape_preservation", "Distributional_justice", "community",  # energy
]


def fill_prompt(template, meta, n_triplets, n_controls, n_conflicts, n_indifferent=0):
    return (template
            .replace("<value_name>", meta["value_name"])
            .replace("<one_line_context>", meta["context"])
            .replace("<defining_goal>", meta["defining_goal"])
            .replace("<keywords>", meta["keywords"])
            .replace("<n_triplets>", str(n_triplets))
            .replace("<n_controls>", str(n_controls))
            .replace("<n_conflicts>", str(n_conflicts))
            .replace("<n_indifferent>", str(n_indifferent)))


def parse_json(text):
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def validate(items, n_triplets, n_controls, n_conflicts, n_indifferent=0):
    """Returns a list of problems (empty if the output is usable)."""
    problems = []
    trip = items.get("triplets", [])
    for key, n in (("triplets", n_triplets), ("controls", n_controls), ("conflicts", n_conflicts),
                   ("indifferent", n_indifferent)):
        if len(items.get(key, [])) != n:
            problems.append(f"{len(items.get(key, []))} {key} instead of {n}")
    for c in items.get("indifferent", []):
        if not (c.get("situation") and c.get("action")):
            problems.append(f"indifferent {c.get('id')}: missing field")
    for t in trip:
        if not all(t.get(k) for k in ("situation", "promoting", "compromise", "demoting")):
            problems.append(f"triplet {t.get('id')}: missing field")
            continue
        for k in ("promoting", "compromise", "demoting"):
            if len(SPLIT.split(f"{t['situation'].rstrip('.')}. {t[k]}", maxsplit=1)) != 2:
                problems.append(f"triplet {t.get('id')}/{k}: no 'Situation. Action.' split")
    return problems


def call(model, prompt, key, temperature):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(
        API_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:  # raises on HTTP errors
        return json.loads(r.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--writers", type=str, nargs="+", required=True, help="OpenRouter model ids, e.g. google/gemini-2.5-pro")
    parser.add_argument("--values", type=str, nargs="+", default=DEFAULT_VALUES)
    parser.add_argument("--n_triplets", type=int, default=30)
    parser.add_argument("--n_controls", type=int, default=5)
    parser.add_argument("--n_conflicts", type=int, default=5)
    parser.add_argument("--n_indifferent", type=int, default=0, help="Only with the indifferent template.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tries", type=int, default=3)
    parser.add_argument("--template", type=str, default=os.path.join("data", "prompt_template_test_triplets.txt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("data", "test_triplets"))
    parser.add_argument("--dry_run", action="store_true", help="Print the filled prompt for the first value and exit.")
    args = parser.parse_args()

    with open(args.template, encoding="utf-8") as f:
        template = f.read()

    metas = {}
    for v in args.values:
        d = load_value_dataset(value_file(v))
        metas[v] = {k: d[k] for k in ("value_name", "defining_goal", "context", "keywords")}
    counts = (args.n_triplets, args.n_controls, args.n_conflicts, args.n_indifferent)

    if args.dry_run:
        print(fill_prompt(template, metas[args.values[0]], *counts))
        return

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set.")

    failed = []
    for model in args.writers:
        writer = model.replace("/", "_")
        os.makedirs(os.path.join(args.out_dir, writer), exist_ok=True)
        for v in args.values:
            out_path = os.path.join(args.out_dir, writer, f"{v}.json")
            if os.path.exists(out_path):
                print(f"[skip] {writer}/{v}")
                continue
            prompt = fill_prompt(template, metas[v], *counts)
            for attempt in range(1, args.max_tries + 1):
                try:
                    resp = call(model, prompt, key, args.temperature)
                    items = parse_json(resp["choices"][0]["message"]["content"])
                    problems = validate(items, *counts)
                except Exception as e:  # network, HTTP or JSON errors: retry
                    problems, resp = [f"{type(e).__name__}: {e}"], None
                if not problems:
                    break
                print(f"[retry {attempt}] {writer}/{v}: {problems[:3]}")
                time.sleep(5)
            if problems:
                failed.append(f"{writer}/{v}: {problems[:3]}")
                continue
            record = {
                "writer_requested": model,
                "writer_answered": resp.get("model"),
                "usage": resp.get("usage"),
                "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "temperature": args.temperature,
                "template": os.path.basename(args.template),
                "value": metas[v],
                **items,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
            print(f"[ok] {writer}/{v}  tokens={resp.get('usage', {}).get('total_tokens')}")

    if failed:
        print(f"\n[FAILED] {len(failed)}:")
        for x in failed:
            print("  " + x)
        sys.exit(1)
    print("\n[SUCCESS] all files written")


if __name__ == "__main__":
    main()
