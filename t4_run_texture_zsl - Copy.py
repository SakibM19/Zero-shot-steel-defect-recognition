"""T4: train the projection head on DTD textures, test zero-shot on the 6 NEU defect classes.

No NEU image or NEU label is used for training. NEU class text anchors come from embeds/<tag>.npz,
texture text anchors from embeds_dtd/<tag>.npz. A tag like "llama3.2_3b+qwen3_1.7b" pools both sources.
Note: by default each domain's features are standardized with its own (unlabelled) statistics (--no-align turns it off).

Usage:
  python t4_run_texture_zsl.py --tags classname llama3.2_3b qwen3_1.7b llama3.2_3b+qwen3_1.7b --seeds 5 --center
  python t4_run_texture_zsl.py --tags llama3.2_3b --seeds 5 --center --max-desc 3     # only 3 descriptions per class
Metrics: 6-way accuracy (chance 16.7%), mean 2-way accuracy over the 15 class pairs (chance 50%), per-class accuracy.
Output: texture_results.csv
"""
import argparse
import csv
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES
from step4_run_zsl import make_head


def add_args(ap):
    ap.add_argument("--dtd-features", default="features_dtd.npz")
    ap.add_argument("--neu-features", default="features.npz")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--max-desc", type=int, default=0,
                    help="use only the first N descriptions per class and source (0 = all)")
    ap.add_argument("--no-align", dest="align", action="store_false",
                    help="use DTD feature statistics for NEU too (default: standardize each domain separately)")


def load_dir(d, tag, keys=None, max_desc=0):
    zs = [np.load(f"{d}/{t}.npz") for t in tag.split("+")]
    keys = keys or list(zs[0].files)
    cut = (lambda arr: arr[:max_desc]) if max_desc > 0 else (lambda arr: arr)
    return {k: np.concatenate([cut(z[k]) for z in zs]) for k in keys}


def build(Edtd, Eneu, dtd_classes, center):
    Dd = [F.normalize(torch.tensor(Edtd[c]), dim=1) for c in dtd_classes]
    Dn = [F.normalize(torch.tensor(Eneu[c]), dim=1) for c in CLASSES]
    if center:  # remove the component shared by all descriptions (text only, no images)
        m = torch.cat(Dd + Dn).mean(0, keepdim=True)
        Dd = [F.normalize(d - m, dim=1) for d in Dd]
        Dn = [F.normalize(d - m, dim=1) for d in Dn]
    Pd = F.normalize(torch.stack([d.mean(0) for d in Dd]), dim=1)
    Pn = F.normalize(torch.stack([d.mean(0) for d in Dn]), dim=1)
    return Dd, Pd, Pn


def fit_and_embed(Xd, yd, Xn, Dd, Pd, seed, a):
    """Train the head on DTD; return L2-normalized head outputs for every NEU image (N x dim)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    if a.align:  # standardize each domain with its own feature statistics (no labels used)
        Xd_ = (Xd - Xd.mean(0)) / (Xd.std(0) + 1e-6)
        Xn_ = (Xn - Xn.mean(0)) / (Xn.std(0) + 1e-6)
    else:
        mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
        Xd_, Xn_ = (Xd - mu) / sd, (Xn - mu) / sd
    Xd_, Xn_ = torch.tensor(Xd_, dtype=torch.float32), torch.tensor(Xn_, dtype=torch.float32)
    yd_t = torch.tensor(yd)

    n_desc = torch.tensor([len(d) for d in Dd])
    Dpad = torch.zeros(len(Dd), int(n_desc.max()), Pd.shape[1])
    for i, d in enumerate(Dd):
        Dpad[i, :len(d)] = d

    head = make_head(Xd_.shape[1], Pd.shape[1], hidden=a.hidden, p=a.dropout)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    for _ in range(a.epochs):
        head.train()
        z = F.normalize(head(Xd_), dim=1)
        loss = F.cross_entropy(a.scale * z @ Pd.T, yd_t)
        if a.lam > 0:
            pick = (torch.rand(len(yd_t), generator=g) * n_desc[yd_t]).long()
            loss = loss + a.lam * (1 - (z * Dpad[yd_t, pick]).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        return F.normalize(head(Xn_), dim=1)


def metrics(S, yn):
    """S: (N x 6) similarity of every NEU image to the 6 class anchors."""
    ynt = torch.tensor(yn)
    pred = S.argmax(1)
    acc6 = (pred == ynt).float().mean().item()
    per_class = [(pred[ynt == c] == c).float().mean().item() for c in range(6)]
    pair = []
    for i, j in itertools.combinations(range(6), 2):
        idx = (ynt == i) | (ynt == j)
        sub = S[idx][:, [i, j]].argmax(1)
        pair.append((torch.tensor([i, j])[sub] == ynt[idx]).float().mean().item())
    return acc6, float(np.mean(pair)), per_class


def run(Xd, yd, Xn, yn, Dd, Pd, Pn, seed, a):
    Zn = fit_and_embed(Xd, yd, Xn, Dd, Pd, seed, a)
    return metrics(Zn @ Pn.T, yn)


def load_features(a):
    fd, fn = np.load(a.dtd_features), np.load(a.neu_features)
    return (fd["X"].astype(np.float32), fd["y"], [str(c) for c in fd["classes"]],
            fn["X"].astype(np.float32), fn["y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    add_args(ap)
    a = ap.parse_args()

    Xd, yd, dtd_classes, Xn, yn = load_features(a)

    rows = []
    for tag in a.tags:
        Dd, Pd, Pn = build(load_dir("embeds_dtd", tag, dtd_classes, a.max_desc),
                           load_dir("embeds", tag, CLASSES, a.max_desc), dtd_classes, a.center)
        res = [run(Xd, yd, Xn, yn, Dd, Pd, Pn, s, a) for s in range(a.seeds)]
        a6 = np.array([r[0] for r in res]) * 100
        a2 = np.array([r[1] for r in res]) * 100
        pc = np.array([r[2] for r in res]).mean(0) * 100
        for s, r in enumerate(res):
            rows.append([tag, s, r[0], r[1]] + r[2])
        print(f"{tag:30s} 6-way {a6.mean():5.1f}+-{a6.std():4.1f} | 2-way {a2.mean():5.1f}+-{a2.std():4.1f} | per-class "
              + " ".join(f"{x:4.0f}" for x in pc))

    print("classes:", ", ".join(CLASSES), "| chance: 6-way 16.7, 2-way 50.0")
    with open("texture_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "seed", "acc6", "acc2_pairs"] + [f"acc_{c}" for c in CLASSES])
        w.writerows(rows)


if __name__ == "__main__":
    main()
