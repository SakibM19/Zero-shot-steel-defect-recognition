"""Why do some LLMs work and others don't? Text-only diagnostic (no images, no training, runs in seconds).

For each text source, after the same centering as t4 (--center):
  neu_sim   mean pairwise cosine between the 6 NEU class anchors   (lower = anchors more distinct)
  dtd_sim   mean pairwise cosine between the 47 DTD class anchors  (lower = more distinct)
  consist   mean cosine between a description and its own class anchor (higher = descriptions agree with each other)

Usage: python anchor_diagnostics.py --tags gemma3_1b qwen3_1.7b llama3.2_3b gemma3_4b qwen3_4b-instruct --center
Compare the columns with the t4 accuracies. With only 5 LLMs this is suggestive, not proof.
"""
import argparse

import numpy as np
import torch

from common import CLASSES
from t4_run_texture_zsl import build, load_dir


def offdiag_mean(P):
    S = P @ P.T
    n = len(P)
    return ((S.sum() - S.diagonal().sum()) / (n * (n - 1))).item()


def consistency(D, P):
    return float(np.mean([(d @ P[i]).mean().item() for i, d in enumerate(D)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--dtd-features", default="features_dtd.npz")
    a = ap.parse_args()
    dtd_classes = [str(c) for c in np.load(a.dtd_features)["classes"]]

    print(f"{'text source':24s} {'neu_sim':>8s} {'dtd_sim':>8s} {'consist':>8s}")
    for tag in a.tags:
        Dd, Pd, Pn = build(load_dir("embeds_dtd", tag, dtd_classes), load_dir("embeds", tag, CLASSES),
                           dtd_classes, a.center)
        Dn = [torch.nn.functional.normalize(torch.tensor(load_dir("embeds", tag, CLASSES)[c]), dim=1) for c in CLASSES]
        if a.center:  # same centering vector as build()
            m = torch.cat(Dd + [torch.nn.functional.normalize(torch.tensor(load_dir("embeds", tag, CLASSES)[c]), dim=1)
                                for c in CLASSES]).mean(0, keepdim=True)
            Dn = [torch.nn.functional.normalize(d - m, dim=1) for d in Dn]
        print(f"{tag:24s} {offdiag_mean(Pn):8.3f} {offdiag_mean(Pd):8.3f} {consistency(Dn, Pn):8.3f}")


if __name__ == "__main__":
    main()
