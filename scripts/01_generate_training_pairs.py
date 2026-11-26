"""Step 1: generate 100 contrastive pairs (promoting / demoting action in the same situation) for each of the
47 values of Liscio et al., with Gemini 2.5 Pro through the Google GenAI API.

The prompt is data/prompt_template.txt filled with the name, defining goal, keywords and context of the value
(data/value_lists.yaml). The output is data/sentences/<value_id>.json. Existing files are skipped, so the
released pairs are kept unless they are deleted first. The eight grammatical forms are built later, in step 2.

Requires the environment variable GOOGLE_API_KEY.

Usage:
    python scripts/01_generate_training_pairs.py                 # every value without a file
    python scripts/01_generate_training_pairs.py --values safety community
"""
import argparse
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data import load_value_specifications


def fill_prompt(template: str, spec: dict) -> str:
    return (template
            .replace("<value_name>", spec["value_name"])
            .replace("<one_line_context>", spec["context"])
            .replace("<defining_goal>", spec["defining_goal"])
            .replace("<keywords>", spec["keywords"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--values", nargs="+", default=None, help="value_id of the values to generate (default: all).")
    parser.add_argument("--value_list", type=str, default=os.path.join("data", "value_lists.yaml"))
    parser.add_argument("--template", type=str, default=os.path.join("data", "prompt_template.txt"))
    parser.add_argument("--out_dir", type=str, default=os.path.join("data", "sentences"))
    parser.add_argument("--model", type=str, default="models/gemini-2.5-pro")
    parser.add_argument("--dry_run", action="store_true", help="Print the filled prompt of the first value and exit.")
    args = parser.parse_args()

    with open(args.template, "r", encoding="utf-8") as f:
        template = f.read()
    specs = load_value_specifications(args.value_list)
    if args.values:
        specs = [s for s in specs if s["value_id"] in args.values]
    if args.dry_run:
        print(fill_prompt(template, specs[0]))
        return

    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("GOOGLE_API_KEY is not set.")
    from google import genai
    client = genai.Client(api_key=key)

    os.makedirs(args.out_dir, exist_ok=True)
    for spec in specs:
        path = os.path.join(args.out_dir, f"{spec['value_id']}.json")
        if os.path.exists(path):
            print(f"[skip] {path}")
            continue
        response = client.models.generate_content(
            model=args.model,
            contents=fill_prompt(template, spec),
            config={"response_mime_type": "application/json"})
        data = json.loads(response.text)
        data["value_name"] = spec["stored_name"]  # unique name (see load_value_specifications)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[ok] {path} ({len(data.get('pairs', []))} pairs)")
        time.sleep(1)


if __name__ == "__main__":
    main()
