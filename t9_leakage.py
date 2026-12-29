"""T9: lexical-leakage ablation. Do the NEU results depend on DTD classes whose names resemble the defects?

Conditions (same training recipe as t4, same seeds):
  full          all 47 DTD classes
  drop-strict   remove pitted, cracked, scaly
  drop-broad    remove those plus other classes close to a defect name or look (see BROAD below)
  random-k      remove the same NUMBER of classes as drop-broad, chosen at random from the other classes
                (fresh random draws; this controls for simply having fewer training classes)

Dropped classes are removed from the training images AND from the text used for centering, so nothing
about them reaches the head. If drop-broad stays near full (and above random-k is not needed), the
transfer is not explained by shared vocabulary; if it falls to chance, it was.

  drop-nearest-K  (with --nearest K) remove the K DTD classes whose text anchor is closest (cosine, after the same
                centering) to ANY of the six defect anchors: an objective rule, no hand-picking, chosen per text source

Usage (about 5 minutes per tag with --draws 5):
  python t9_leakage.py --tags llama3.2_3b qwen3_4b-instruct --seeds 5 --center --draws 5
Output: t9_leakage.csv
"""
import argparse
import csv

import numpy as np

from common import CLASSES
from t4_run_texture_zsl import add_args, build, fit_and_embed, load_dir, load_features, metrics

STRICT = ["pitted", "cracked", "scaly"]
BROAD = STRICT + ["porous", "perforated", "potholed", "blotchy", "stained", "smeared", "lined", "grooved",
                  "flecked", "freckled", "crosshatched", "veined", "wrinkled", "bumpy", "striped"]


def run_condition(Xd, yd, Xn, yn, dtd_classes, Edtd, Eneu, drop, a):
    """Train on DTD without the `drop` classes; return (n_classes, [(acc6, acc2), ...] over seeds)."""
    keep_idx = [i for i, c in enumerate(dtd_classes) if c not in drop]
    names = [dtd_classes[i] for i in keep_idx]
    remap = {old: new for new, old in enumerate(keep_idx)}
    mask = np.isin(yd, keep_idx)
    Xs, ys = Xd[mask], np.array([remap[int(v)] for v in yd[mask]])
    Dd, Pd, Pn = build({c: Edtd[c] for c in names}, Eneu, names, a.center)
    res = []
    for s in range(a.seeds):
        Zn = fit_and_embed(Xs, ys, Xn, Dd, Pd, s, a)
        m = metrics(Zn @ Pn.T, yn)
        res.append((m[0], m[1]))
    return len(names), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=5, help="random-k draws (each run with all seeds)")
    ap.add_argument("--nearest", type=int, default=0, help="also drop the K DTD classes nearest to the defect anchors")
    ap.add_argument("--only-nearest", action="store_true", help="run only the drop-nearest condition (fast)")
    add_args(ap)
    a = ap.parse_args()

    Xd, yd, dtd_classes, Xn, yn = load_features(a)
    for group in (STRICT, BROAD):
        missing = [c for c in group if c not in dtd_classes]
        if missing:
            print("WARNING, not DTD classes (ignored):", missing)
    strict = [c for c in STRICT if c in dtd_classes]
    broad = [c for c in BROAD if c in dtd_classes]
    others = [c for c in dtd_classes if c not in broad]
    print(f"{len(dtd_classes)} DTD classes | strict drops {len(strict)} | broad drops {len(broad)}: {broad}")

    rng = np.random.RandomState(7)
    rows = []
    for tag in a.tags:
        Edtd = load_dir("embeds_dtd", tag, dtd_classes, a.max_desc)
        Eneu = load_dir("embeds", tag, CLASSES, a.max_desc)
        conds = []
        if not a.only_nearest:
            conds = [("full", [], 1), ("drop-strict", strict, 1), ("drop-broad", broad, 1)]
            for d in range(a.draws):
                conds.append((f"random-{len(broad)}", list(rng.choice(others, size=len(broad), replace=False)), d + 1))
        if a.nearest > 0:
            _, Pd_all, Pn_all = build(Edtd, Eneu, dtd_classes, a.center)
            sim = (Pd_all @ Pn_all.T).max(1).values.numpy()
            near = [dtd_classes[i] for i in np.argsort(-sim)[:a.nearest]]
            print(f"nearest {a.nearest} DTD classes to the defect anchors ({tag}): {near}")
            conds.append((f"drop-nearest-{a.nearest}", near, 1))
        print(f"--- {tag} (chance: 6-way 16.7, 2-way 50.0)")
        pooled = {}
        for name, drop, draw in conds:
            n, res = run_condition(Xd, yd, Xn, yn, dtd_classes, Edtd, Eneu, drop, a)
            for s, (a6, a2) in enumerate(res):
                rows.append([tag, name, draw, n, s, a6, a2])
            pooled.setdefault(name, []).extend(res)
            if not name.startswith("random"):
                r = np.array(res) * 100
                print(f"{name:14s} classes {n:2d} | 6-way {r[:, 0].mean():5.1f}+-{r[:, 0].std():4.1f} | "
                      f"2-way {r[:, 1].mean():5.1f}+-{r[:, 1].std():4.1f}")
        for name, res in pooled.items():
            if name.startswith("random"):
                r = np.array(res) * 100
                print(f"{name:14s} classes {47 - len(broad):2d} | 6-way {r[:, 0].mean():5.1f}+-{r[:, 0].std():4.1f} | "
                      f"2-way {r[:, 1].mean():5.1f}+-{r[:, 1].std():4.1f}   ({a.draws} random draws x {a.seeds} seeds)")

    with open("t9_leakage.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "condition", "draw", "n_classes", "seed", "acc6", "acc2_pairs"])
        w.writerows(rows)
    print("saved t9_leakage.csv")


if __name__ == "__main__":
    main()
