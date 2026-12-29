"""Step 6 (baseline): CLIP zero-shot on NEU (no training needed) + CLIP image-encoder latency and size.

Usage: python step6_clip_baseline.py --data "C:\\path\\to\\NEU"
Needs: pip install transformers   (downloads openai/clip-vit-base-patch32 once, ~600 MB)
Reports 6-way accuracy (chance 16.7%), mean 2-way accuracy over the 15 class pairs (chance 50%),
per-class accuracy, model size, and CPU latency of the image encoder (batch 1, same thread count as step5).
"""
import argparse
import itertools
import time

import numpy as np
import torch
from PIL import Image

from common import CLASSES, PRETTY, list_images


def embed_batch(model, text_inputs, pixel_values):
    """Use the main forward pass: its text_embeds / image_embeds are stable across transformers versions."""
    out = model(**text_inputs, pixel_values=pixel_values)
    return out.text_embeds, out.image_embeds


def image_latency_ms(model, pixel_values, runs=30):
    x = pixel_values[:1]
    with torch.no_grad():
        for _ in range(5):
            model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
        t = []
        for _ in range(runs):
            s = time.perf_counter()
            model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
            t.append((time.perf_counter() - s) * 1000)
    return float(np.mean(t)), float(np.std(t))


def main():
    from transformers import CLIPModel, CLIPProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    model = CLIPModel.from_pretrained(a.model).eval()
    proc = CLIPProcessor.from_pretrained(a.model)
    items = list_images(a.data)
    y = np.array([c for _, c in items])
    print(f"{len(items)} images, per class: {np.bincount(y, minlength=6).tolist()}")

    prompts = [f"a grayscale photo of {p} defect on a steel surface" for p in PRETTY]
    text_inputs = proc(text=prompts, return_tensors="pt", padding=True)
    T, feats, first_pixels = None, [], None
    with torch.no_grad():
        for i in range(0, len(items), 32):
            imgs = [Image.open(p).convert("RGB") for p, _ in items[i:i + 32]]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"]
            if first_pixels is None:
                first_pixels = px
            t, f = embed_batch(model, text_inputs, px)
            if T is None:
                T = torch.nn.functional.normalize(t, dim=1)
            feats.append(torch.nn.functional.normalize(f, dim=1))
            print(f"{min(i + 32, len(items))}/{len(items)}", end="\r")
        S = torch.cat(feats) @ T.T

    pred = S.argmax(1).numpy()
    six = (pred == y).mean()
    per_class = [(pred[y == c] == c).mean() * 100 for c in range(6)]
    pair_acc = []
    for pair in itertools.combinations(range(6), 2):
        idx = np.where(np.isin(y, pair))[0]
        sub = S[idx][:, list(pair)].argmax(1).numpy()
        pair_acc.append((np.array(pair)[sub] == y[idx]).mean())
    size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    img_size = sum(p.numel() * p.element_size() for p in list(model.vision_model.parameters())
                   + list(model.visual_projection.parameters())) / 1e6
    lat = image_latency_ms(model, first_pixels)
    print(f"\nCLIP 6-way acc {six * 100:.1f} | 2-way over 15 pairs {np.mean(pair_acc) * 100:.1f}+-{np.std(pair_acc) * 100:.1f}")
    print("per-class (%): " + ", ".join(f"{c} {v:.0f}" for c, v in zip(CLASSES, per_class)))
    print(f"model size {size:.0f} MB (image encoder only {img_size:.0f} MB) | "
          f"image-encoder latency {lat[0]:.1f}+-{lat[1]:.1f} ms (batch 1, {a.threads} threads)")


if __name__ == "__main__":
    main()
