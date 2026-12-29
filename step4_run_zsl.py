"""Step 4: train the 2-layer projection head on seen classes, test on held-out (unseen) classes.

Protocol: every pair of the 6 NEU classes is held out once (15 splits) x seeds.
Metrics: ZSL acc (unseen images, candidates = unseen classes only),
         GZSL seen acc / unseen acc / harmonic mean H (candidates = all 6 classes).

Usage: python step4_run_zsl.py --tags classname template llama3.2_3b gemma3_4b --seeds 3
Output: results.csv, results_table.tex (and a printed summary)
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CLASSES


def load_text(tag, center=False):
    z = np.load(f"embeds/{tag}.npz")
    D = [torch.tensor(z[c]) for c in CLASSES]                      # per-description vectors
    D = [F.normalize(d, dim=1) for d in D]
    if center:
        # Remove the component shared by ALL descriptions (the common prompt wording), so that
        # class anchors differ by what is class-specific. Uses text only, never images.
        m = torch.cat(D).mean(0, keepdim=True) if D[0].shape[0] > 1 else torch.stack([d.mean(0) for d in D]).mean(0, keepdim=True)
        D = [F.normalize(d - m, dim=1) for d in D]
    P = F.normalize(torch.stack([d.mean(0) for d in D]), dim=1)    # class prototypes (6, dim)
    return D, P


def make_head(din, dout, hidden=512, p=0.3):
    if hidden == 0:  # purely linear head (fewer parameters, less overfitting to 4 seen classes)
        return nn.Sequential(nn.Dropout(p), nn.Linear(din, dout))
    return nn.Sequential(nn.Dropout(p), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, dout))


def run_split(X, y, D, P, unseen, seed, a):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    seen = [c for c in range(6) if c not in unseen]

    tr_idx, te_idx = [], []
    for c in seen:  # 80/20 split inside seen classes
        idx = rng.permutation(np.where(y == c)[0])
        k = int(0.8 * len(idx))
        tr_idx += idx[:k].tolist()
        te_idx += idx[k:].tolist()
    un_idx = np.where(np.isin(y, unseen))[0]

    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-6
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    Xtr, ytr = Xn[tr_idx], yt[tr_idx]
    seen_t = torch.tensor(seen)
    remap = {c: i for i, c in enumerate(seen)}
    ytr_local = torch.tensor([remap[int(c)] for c in ytr])
    P_seen = P[seen_t]

    # padded tensor of per-description vectors so sampling is vectorized (fast)
    n_desc = torch.tensor([len(d) for d in D])
    Dpad = torch.zeros(len(D), int(n_desc.max()), P.shape[1])
    for i, d in enumerate(D):
        Dpad[i, :len(d)] = d

    head = make_head(Xn.shape[1], P.shape[1], hidden=a.hidden, p=a.dropout)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    for _ in range(a.epochs):
        head.train()
        z = F.normalize(head(Xtr), dim=1)
        loss = F.cross_entropy(a.scale * z @ P_seen.T, ytr_local)
        if a.lam > 0:  # pull toward a randomly sampled description of the true class
            pick = (torch.rand(len(ytr), generator=g) * n_desc[ytr]).long()
            tgt = Dpad[ytr, pick]
            loss = loss + a.lam * (1 - (z * tgt).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        Z = F.normalize(head(Xn), dim=1)
        un_t = torch.tensor(unseen)
        zsl = (un_t[(Z[un_idx] @ P[un_t].T).argmax(1)] == yt[un_idx]).float().mean().item()
        bias = torch.zeros(P.shape[0])
        bias[seen_t] = a.gamma  # calibrated stacking: penalize seen classes in GZSL (gamma=0 -> off)
        acc_s = ((Z[te_idx] @ P.T - bias).argmax(1) == yt[te_idx]).float().mean().item()
        acc_u = ((Z[un_idx] @ P.T - bias).argmax(1) == yt[un_idx]).float().mean().item()
    h = 0.0 if acc_s + acc_u == 0 else 2 * acc_s * acc_u / (acc_s + acc_u)
    return zsl, acc_s, acc_u, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--features", default="features.npz")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of description-matching loss (0 = off)")
    ap.add_argument("--center", action="store_true",
                    help="subtract the mean text embedding before building class anchors (recommended)")
    ap.add_argument("--hidden", type=int, default=512, help="hidden units of the head (0 = linear head)")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.0,
                    help="GZSL calibration: subtract this from seen-class cosine scores (0 = off; try 0.05-0.3)")
    a = ap.parse_args()

    f = np.load(a.features)
    X, y = f["X"].astype(np.float32), f["y"]
    pairs = list(itertools.combinations(range(6), 2))
    rows = []
    for tag in a.tags:
        D, P = load_text(tag, a.center)
        for pair in pairs:
            for s in range(a.seeds):
                zsl, sa, ua, h = run_split(X, y, D, P, list(pair), s, a)
                rows.append([tag, "+".join(CLASSES[c] for c in pair), s, zsl, sa, ua, h])
        r = np.array([row[3:] for row in rows if row[0] == tag])
        print(f"{tag:28s} ZSL {r[:,0].mean()*100:5.1f}+-{r[:,0].std()*100:4.1f} | "
              f"seen {r[:,1].mean()*100:5.1f} unseen {r[:,2].mean()*100:5.1f} H {r[:,3].mean()*100:5.1f}")

    with open("results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "unseen_pair", "seed", "zsl_acc", "gzsl_seen", "gzsl_unseen", "gzsl_H"])
        w.writerows(rows)

    lines = ["\\begin{tabular}{lcccc}", "\\hline", "Text source & ZSL & Seen & Unseen & H \\\\", "\\hline"]
    for tag in a.tags:
        r = np.array([row[3:] for row in rows if row[0] == tag]) * 100
        lines.append(f"{tag.replace('_', chr(92) + '_')} & {r[:,0].mean():.1f}$\\pm${r[:,0].std():.1f} & "
                     f"{r[:,1].mean():.1f} & {r[:,2].mean():.1f} & {r[:,3].mean():.1f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    Path("results_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("chance for 2-way ZSL = 50.0 | saved results.csv, results_table.tex")


if __name__ == "__main__":
    main()