"""Merge several text sources into one ensemble anchor set (pools their descriptions per class).

Usage: python merge_embeds.py --tags llama3.2_3b qwen3_1.7b gemma3_1b --name ens3
Then:  python step4_run_zsl.py --tags ens3 --seeds 3 --center
Only combine sources with the SAME embedding dimension (all prose descriptions: 768-d; do not mix with attr_*).
"""
import argparse

import numpy as np

from common import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()

srcs = [np.load(f"embeds/{t}.npz") for t in a.tags]
dims = {s[CLASSES[0]].shape[1] for s in srcs}
assert len(dims) == 1, f"different embedding dimensions: {dims}"
np.savez(f"embeds/{a.name}.npz", **{c: np.concatenate([s[c] for s in srcs]) for c in CLASSES})
print(f"saved embeds/{a.name}.npz from {a.tags}: " + ", ".join(f"{c}={sum(len(s[c]) for s in srcs)}" for c in CLASSES[:2]) + " ...")
