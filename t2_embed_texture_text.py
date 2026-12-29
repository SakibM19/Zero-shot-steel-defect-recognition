"""T2: embed texture descriptions (and the class-name baseline) with nomic-embed-text.

Usage: python t2_embed_texture_text.py --dtd "E:\\path\\to\\dtd"
Output: embeds_dtd/<tag>.npz (one (n, dim) array per texture class), embeds_dtd/classname.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from step2_embed_text import embed
from t1_gen_texture_descriptions import dtd_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtd", required=True)
    a = ap.parse_args()
    Path("embeds_dtd").mkdir(exist_ok=True)
    classes = dtd_classes(a.dtd)

    np.savez("embeds_dtd/classname.npz", **{c: embed([c]) for c in classes})
    print("saved classname")
    for f in sorted(Path("texture_descriptions").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        missing = [c for c in classes if not data.get(c)]
        if missing:
            print(f"skip {f.stem}: {len(missing)} classes have no descriptions yet (e.g. {missing[:3]})")
            continue
        np.savez(f"embeds_dtd/{f.stem}.npz", **{c: embed(data[c]) for c in classes})
        print("saved", f.stem)


if __name__ == "__main__":
    main()
