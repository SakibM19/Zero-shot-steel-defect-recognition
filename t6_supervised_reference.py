"""T6: supervised reference on the SAME frozen NEU features.

Answers: how many labelled images does a plain linear classifier need to match the zero-shot result?
For each k: draw k labelled images per class, train a linear classifier on standardized features,
evaluate on all remaining NEU images. "all" = 5-fold cross-validation with every label.

Usage: python t6_supervised_reference.py --shots 1 5 20 --seeds 10
Chance for 6-way = 16.7%.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn


def fit_eval(Xtr, ytr, Xte, yte, epochs=200, lr=1e-2, wd=1e-2, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    B = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    ya = torch.tensor(ytr)
    lin = nn.Linear(A.shape[1], 6)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(lin(A), ya)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (lin(B).argmax(1).numpy() == yte).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features.npz")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()

    f = np.load(a.features)
    X, y = f["X"].astype(np.float32), f["y"]
    print(f"{len(y)} images, chance 6-way = 16.7%")

    for k in a.shots:
        accs = []
        for s in range(a.seeds):
            rng = np.random.RandomState(s)
            tr = np.concatenate([rng.permutation(np.where(y == c)[0])[:k] for c in range(6)])
            te = np.setdiff1d(np.arange(len(y)), tr)
            accs.append(fit_eval(X[tr], y[tr], X[te], y[te], seed=s))
        accs = np.array(accs) * 100
        print(f"{k:>3}-shot per class ({6 * k:>4} labels): {accs.mean():5.1f} +- {accs.std():4.1f}  ({a.seeds} draws)")

    accs = []
    rng = np.random.RandomState(0)
    folds = [[] for _ in range(5)]
    for c in range(6):
        for i, idx in enumerate(rng.permutation(np.where(y == c)[0])):
            folds[i % 5].append(idx)
    for i in range(5):
        te = np.array(folds[i])
        tr = np.concatenate([np.array(folds[j]) for j in range(5) if j != i])
        accs.append(fit_eval(X[tr], y[tr], X[te], y[te], seed=i))
    accs = np.array(accs) * 100
    print(f"all labels (5-fold CV, {len(y)} images): {accs.mean():5.1f} +- {accs.std():4.1f}")


if __name__ == "__main__":
    main()
