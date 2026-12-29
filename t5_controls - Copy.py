"""T5: sanity controls for the texture-transfer result.

  normal       correct descriptions on both sides
  shuffle-dtd  the DTD descriptions are randomly reassigned to other DTD classes (training signal is
               meaningless); NEU anchors are correct
  shuffle-neu  trained normally, but the 6 NEU anchors are randomly permuted among the defect classes at
               test time (many random permutations, identity excluded)

If the shuffled scores fall to chance (6-way 16.7, 2-way 50) while "normal" stays above it, the normal result
depends on real description content. If a shuffled score stays well above chance, something else is going on.

Usage: python t5_controls.py --tags llama3.2_3b --seeds 5 --center --perms 30
"""
import argparse

import numpy as np
import torch

from common import CLASSES
from t4_run_texture_zsl import add_args, build, fit_and_embed, load_dir, load_features, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--perms", type=int, default=30, help="random anchor permutations per seed for shuffle-neu")
    add_args(ap)
    a = ap.parse_args()

    Xd, yd, dtd_classes, Xn, yn = load_features(a)
    rng = np.random.RandomState(123)

    for tag in a.tags:
        Dd, Pd, Pn = build(load_dir("embeds_dtd", tag, dtd_classes, a.max_desc),
                           load_dir("embeds", tag, CLASSES, a.max_desc), dtd_classes, a.center)
        res = {"normal": [], "shuffle-dtd": [], "shuffle-neu": []}
        for s in range(a.seeds):
            Zn = fit_and_embed(Xd, yd, Xn, Dd, Pd, s, a)
            m = metrics(Zn @ Pn.T, yn)
            res["normal"].append((m[0], m[1]))
            for _ in range(a.perms):
                perm = rng.permutation(6)
                if (perm == np.arange(6)).all():
                    continue
                m = metrics(Zn @ Pn[perm].T, yn)
                res["shuffle-neu"].append((m[0], m[1]))
            p = rng.permutation(len(Dd))
            Zs = fit_and_embed(Xd, yd, Xn, [Dd[i] for i in p], Pd[torch.tensor(p)], s, a)
            m = metrics(Zs @ Pn.T, yn)
            res["shuffle-dtd"].append((m[0], m[1]))
        print(f"--- {tag} (chance: 6-way 16.7, 2-way 50.0)")
        for name, r in res.items():
            r = np.array(r) * 100
            print(f"{name:12s} 6-way {r[:, 0].mean():5.1f}+-{r[:, 0].std():4.1f} | "
                  f"2-way {r[:, 1].mean():5.1f}+-{r[:, 1].std():4.1f}   (n={len(r)})")


if __name__ == "__main__":
    main()
