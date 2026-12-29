"""Step 1: ask local LLMs (Ollama) for varied visual descriptions of each defect class.

Usage:
  python step1_gen_descriptions.py --models llama3.2:3b gemma3:4b qwen3:4b-instruct qwen3:1.7b --n 10
  python step1_gen_descriptions.py --models llama3.2:3b --n 10 --no-name     # ablation: name hidden
Output: descriptions/<tag>.json  ({class: [description, ...]})
"""
import argparse
import json
import re
from pathlib import Path

from common import CLASSES, PRETTY, ollama_post

PROMPT = (
    "You are a materials inspection expert. In 1-2 sentences, describe how a '{name}' defect "
    "looks in a grayscale close-up image of a hot-rolled steel strip surface (texture, shape, "
    "orientation, contrast, extent). Describe appearance only.{hide} "
    "This is variation #{k} of {n}: use different wording and emphasis from the other variations. "
    "Output only the description."
)


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--no-name", action="store_true")
    ap.add_argument("--out", default="descriptions")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)

    for model in a.models:
        tag = model.replace(":", "_").replace("/", "_") + ("_noname" if a.no_name else "")
        out = {}
        for cname, pretty in zip(CLASSES, PRETTY):
            descs = []
            for k in range(1, a.n + 1):
                hide = " Do not mention the defect's name in your answer." if a.no_name else ""
                prompt = PROMPT.format(name=pretty, hide=hide, k=k, n=a.n)
                r = ollama_post("/api/generate", {
                    "model": model, "prompt": prompt, "stream": False, "think": False,
                    "options": {"temperature": 0.9, "seed": 1000 + k, "num_predict": 120},
                })
                d = clean(r.get("response", ""))
                if d:
                    descs.append(d)
            out[cname] = descs
            print(f"[{tag}] {cname}: {len(descs)} descriptions | e.g. {descs[0][:90] if descs else ''}")
        (Path(a.out) / f"{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
