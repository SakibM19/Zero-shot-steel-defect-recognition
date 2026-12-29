"""T8: paper figures for one text source: confusion matrix and class-similarity heatmap.

Usage: python t8_figures.py --tags llama3.2_3b --seeds 5 --center
Needs: pip install matplotlib
Output: fig_confusion.png/.pdf, fig_similarity.png/.pdf (single-column IEEE width, one sequential hue)
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES
from t4_run_texture_zsl import add_args, build, fit_and_embed, load_dir, load_features

SHORT = ["crazing", "inclusion", "patches", "pitted", "rolled-in", "scratches"]
INK, MUTED, BLUE = "#1f2328", "#6b7280", "#1f5fa8"
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f4f8fc", "#9ec1e6", "#1f5fa8", "#0b2a52"])


def heat(M, title, xlabel, ylabel, path, fmt, vmin=None, vmax=None):
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(M, cmap=CMAP, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(6), SHORT, rotation=40, ha="right")
    ax.set_yticks(range(6), SHORT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    lo, hi = (im.norm.vmin, im.norm.vmax)
    for i in range(6):
        for j in range(6):
            dark = (M[i, j] - lo) / (hi - lo + 1e-9) > 0.55
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6.5,
                    color="white" if dark else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=300)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="text source(s); one figure pair per tag")
    add_args(ap)
    a = ap.parse_args()
    Xd, yd, dtd_classes, Xn, yn = load_features(a)

    for tag in a.tags:
        Dd, Pd, Pn = build(load_dir("embeds_dtd", tag, dtd_classes, a.max_desc),
                           load_dir("embeds", tag, CLASSES, a.max_desc), dtd_classes, a.center)
        conf = np.zeros((6, 6))
        sim = np.zeros((6, 6))
        for s in range(a.seeds):
            Zn = fit_and_embed(Xd, yd, Xn, Dd, Pd, s, a)
            S = (Zn @ Pn.T).numpy()
            pred = S.argmax(1)
            for c in range(6):
                m = yn == c
                conf[c] += np.bincount(pred[m], minlength=6) / m.sum() * 100
                sim[c] += S[m].mean(0)
        conf /= a.seeds
        sim /= a.seeds
        suffix = "" if len(a.tags) == 1 else "_" + tag.replace("+", "_")
        heat(conf, "Confusion (% of true class)", "Predicted class", "True class",
             "fig_confusion" + suffix, "{:.0f}", 0, 100)
        heat(sim, "Mean cosine similarity to class anchors", "Class anchor", "True class",
             "fig_similarity" + suffix, "{:.2f}")
        np.savez(f"fig_data{suffix}.npz", confusion=conf, similarity=sim)
        print(f"[{tag}] saved fig_confusion{suffix}.png/.pdf and fig_similarity{suffix}.png/.pdf; "
              f"diagonal of confusion (%): {np.round(np.diag(conf), 0).tolist()}")


if __name__ == "__main__":
    main()
