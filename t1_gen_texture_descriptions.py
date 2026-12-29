"""T1: local LLM writes descriptions for every DTD texture class (training-side text anchors).

Usage:
  python t1_gen_texture_descriptions.py --dtd "E:\\path\\to\\dtd" --models llama3.2:3b qwen3:1.7b --n 6
Output: texture_descriptions/<tag>.json  ({texture: [description, ...]})
Time: 47 classes x n descriptions per model. Use a smaller --n or a smaller model to save time.
"""
import argparse
import json
import re
from pathlib import Path

from common import ollama_post

PROMPT = (
    "In 1-2 sentences, describe how a '{name}' texture looks in a grayscale close-up photo of a "
    "surface (shape of the marks, pattern, orientation, density, contrast). Describe appearance only. "
    "This is variation #{k} of {n}: use different wording and emphasis from the other variations. "
    "Output only the description."
)


def dtd_classes(root):
    root = Path(root)
    img = root / "images" if (root / "images").is_dir() else root
    return sorted(p.name for p in img.iterdir() if p.is_dir())


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtd", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="texture_descriptions")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    classes = dtd_classes(a.dtd)
    print(f"{len(classes)} texture classes found")
    assert len(classes) > 0, "no class folders found under the DTD path"

    for model in a.models:
        tag = model.replace(":", "_").replace("/", "_")
        path = Path(a.out) / f"{tag}.json"
        out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}  # resume support
        for i, name in enumerate(classes, 1):
            if len(out.get(name, [])) >= a.n:
                continue
            descs = []
            for k in range(1, a.n + 1):
                r = ollama_post("/api/generate", {
                    "model": model, "prompt": PROMPT.format(name=name, k=k, n=a.n),
                    "stream": False, "think": False,
                    "options": {"temperature": 0.9, "seed": 3000 + k, "num_predict": 110},
                })
                d = clean(r.get("response", ""))
                if d:
                    descs.append(d)
            out[name] = descs
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")  # save after every class
            print(f"[{tag}] {i}/{len(classes)} {name}: {len(descs)} | {descs[0][:70] if descs else ''}")
    print("done")


if __name__ == "__main__":
    main()
