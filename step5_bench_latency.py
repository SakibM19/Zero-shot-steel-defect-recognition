"""Step 5: CPU latency and model size of the deployed model (MobileNetV3 + 2-layer head).

Latency does not depend on trained weights, so random head weights are fine.
Usage: python step5_bench_latency.py [--arch large|small] [--threads 4]
"""
import argparse
import time

import numpy as np
import torch

from step3_extract_features import build_backbone, features
from step4_run_zsl import make_head


def mb(module):
    return sum(p.numel() * p.element_size() for p in module.parameters()) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="large")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    bb = build_backbone(a.arch)
    din = 960 if a.arch == "large" else 576
    head = make_head(din, a.dim).eval()
    protos = torch.randn(6, a.dim)
    x = torch.randn(1, 3, 224, 224)

    def infer():
        z = torch.nn.functional.normalize(head(features(bb, x)), dim=1)
        return (z @ protos.T).argmax(1)

    with torch.no_grad():
        for _ in range(20):
            infer()
        t = []
        for _ in range(a.runs):
            s = time.perf_counter()
            infer()
            t.append((time.perf_counter() - s) * 1000)
    t = np.array(t)
    print(f"arch={a.arch} threads={a.threads}")
    print(f"latency ms (batch 1, CPU): mean {t.mean():.2f}  std {t.std():.2f}  p95 {np.percentile(t, 95):.2f}")
    print(f"size MB fp32: backbone {mb(bb.features):.2f}  head {mb(head):.2f}  "
          f"total {mb(bb.features) + mb(head):.2f}  (+ prototypes {protos.numel() * 4 / 1e6:.3f})")
    try:
        import psutil
        print(f"process RSS MB: {psutil.Process().memory_info().rss / 1e6:.0f}")
    except ImportError:
        print("pip install psutil to also report process memory")


if __name__ == "__main__":
    main()
