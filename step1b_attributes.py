"""Step 1b (attribute variant): the local LLM scores each defect class on visual attributes (0-10).

Instead of a 768-d text embedding, each class gets a short, interpretable attribute vector.
The same step4_run_zsl.py works on it unchanged (head output dimension = number of attributes).

Usage:
  python step1b_attributes.py --models llama3.2:3b qwen3:1.7b --samples 10
  python step4_run_zsl.py --tags attr_llama3.2_3b attr_qwen3_1.7b --seeds 3 --center
  python step5_bench_latency.py --dim 12      # latency with the attribute-sized head
Output: embeds/attr_<model>.npz (one (samples, n_attributes) array per class), attributes/<model>.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from common import CLASSES, PRETTY, ollama_post

ATTRS = [
    "thin_linear_marks", "network_of_fine_cracks", "dark_spots_or_blobs", "bright_regions",
    "many_small_isolated_spots", "large_irregular_patches", "strong_orientation",
    "coarse_rough_texture", "small_pits_or_depressions", "high_contrast_with_background",
    "covers_large_area", "thin_narrow_features",
]

PROMPT = (
    "You are a materials inspection expert looking at a grayscale close-up image of a hot-rolled "
    "steel strip surface that has a '{name}' defect. Rate how strongly each visual attribute is "
    "present in such an image, as an integer from 0 (absent) to 10 (very strong). "
    "Reply with ONLY a JSON object with exactly these keys: {keys}."
)


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        v = [float(d[k]) for k in ATTRS]
    except Exception:
        return None
    return [min(10.0, max(0.0, x)) for x in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=10)
    a = ap.parse_args()
    Path("embeds").mkdir(exist_ok=True)
    Path("attributes").mkdir(exist_ok=True)

    for model in a.models:
        tag = model.replace(":", "_").replace("/", "_")
        out, raw = {}, {}
        for cname, pretty in zip(CLASSES, PRETTY):
            vecs = []
            tries = 0
            while len(vecs) < a.samples and tries < a.samples * 3:
                tries += 1
                r = ollama_post("/api/generate", {
                    "model": model, "prompt": PROMPT.format(name=pretty, keys=", ".join(ATTRS)),
                    "stream": False, "think": False, "format": "json",
                    "options": {"temperature": 0.7, "seed": 2000 + tries, "num_predict": 200},
                })
                v = parse(r.get("response", ""))
                if v is not None:
                    vecs.append(v)
            assert vecs, f"no valid attribute JSON from {model} for {cname}"
            out[cname] = np.array(vecs, dtype=np.float32)
            raw[cname] = dict(zip(ATTRS, np.round(out[cname].mean(0), 1).tolist()))
            print(f"[{tag}] {cname}: {len(vecs)} samples | mean attrs "
                  f"{[round(float(x), 1) for x in out[cname].mean(0)]}")
        np.savez(f"embeds/attr_{tag}.npz", **out)
        Path(f"attributes/{tag}.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
