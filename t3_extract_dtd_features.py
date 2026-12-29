"""T3: frozen MobileNetV3 features for DTD images, converted to grayscale to match NEU.

Usage: python t3_extract_dtd_features.py --dtd "E:\\path\\to\\dtd"
Output: features_dtd.npz (X, y, classes)
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from step3_extract_features import build_backbone, features
from t1_gen_texture_descriptions import dtd_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtd", required=True)
    ap.add_argument("--arch", default="large", choices=["large", "small"])
    ap.add_argument("--out", default="features_dtd.npz")
    a = ap.parse_args()

    root = Path(a.dtd)
    img = root / "images" if (root / "images").is_dir() else root
    classes = dtd_classes(a.dtd)
    items = [(str(p), i) for i, c in enumerate(classes) for p in sorted((img / c).iterdir())
             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    print(f"{len(classes)} classes, {len(items)} images")
    assert items, "no images found"

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    m = build_backbone(a.arch)
    X, y = [], []
    with torch.no_grad():
        for i in range(0, len(items), 64):
            b = items[i:i + 64]
            x = torch.stack([tf(Image.open(p).convert("L").convert("RGB")) for p, _ in b])  # grayscale
            X.append(features(m, x).numpy())
            y += [c for _, c in b]
            print(f"{min(i + 64, len(items))}/{len(items)}", end="\r")
    np.savez(a.out, X=np.concatenate(X), y=np.array(y), classes=np.array(classes))
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
