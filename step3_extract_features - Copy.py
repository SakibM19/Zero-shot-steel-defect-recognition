"""Step 3: extract frozen MobileNetV3 features for every NEU image (done once).

Usage: python step3_extract_features.py --data "C:\\path\\to\\NEU" [--arch large|small]
Output: features.npz (X, y, paths)
"""
import argparse

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision import models

from common import CLASSES, list_images


def build_backbone(arch="large"):
    if arch == "large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    else:
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.eval()
    return m


def features(m, x):
    return torch.flatten(m.avgpool(m.features(x)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="large", choices=["large", "small"])
    ap.add_argument("--out", default="features.npz")
    a = ap.parse_args()

    items = list_images(a.data)
    counts = np.bincount([c for _, c in items], minlength=6)
    print("images:", len(items), "per class:", dict(zip(CLASSES, counts.tolist())))
    assert len(items) > 0, "no images found: check --data path / file naming"

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    m = build_backbone(a.arch)
    X, y = [], []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            batch = items[i:i + 64]
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in batch])
            X.append(features(m, x).numpy())
            y += [c for _, c in batch]
            print(f"{min(i + 64, len(items))}/{len(items)}", end="\r")
    np.savez(a.out, X=np.concatenate(X), y=np.array(y), paths=np.array([p for p, _ in items]))
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
