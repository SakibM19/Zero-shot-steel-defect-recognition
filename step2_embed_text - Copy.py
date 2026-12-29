"""Step 2: embed descriptions (and class-name baselines) with nomic-embed-text via Ollama.

Usage: python step2_embed_text.py
Output: embeds/<tag>.npz with one array per class, shape (n_descriptions, dim)
"""
import json
from pathlib import Path

import numpy as np

from common import CLASSES, EMBED_MODEL, PRETTY, ollama_post


def embed(texts):
    r = ollama_post("/api/embed", {"model": EMBED_MODEL, "input": ["classification: " + t for t in texts]})
    return np.array(r["embeddings"], dtype=np.float32)


def main():
    Path("embeds").mkdir(exist_ok=True)

    # baseline 1: class name only; baseline 2: simple template
    np.savez("embeds/classname.npz", **{c: embed([p]) for c, p in zip(CLASSES, PRETTY)})
    np.savez("embeds/template.npz", **{
        c: embed([f"a grayscale photo of {p} defect on a steel surface"]) for c, p in zip(CLASSES, PRETTY)
    })
    print("saved classname, template")

    for f in sorted(Path("descriptions").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        np.savez(f"embeds/{f.stem}.npz", **{c: embed(data[c]) for c in CLASSES})
        print("saved", f.stem)


if __name__ == "__main__":
    main()
