"""X-SDD follow-up, controlled version.

A small local vision model (default gemma3:4b) writes 10 descriptions per class from
5 reference images of that class (2 per image). The reference images are removed from
the test set. Repeated for 3 random draws of reference images, 5 head seeds each.
Run from the project folder:  python ref_test.py --second "E:\\...\\X-SDD"
Output: new_results/ref_summary.txt (send this file). Stopped runs resume.
"""
import argparse
import base64
import io
import json
import re
from pathlib import Path

import numpy as np

import new_tests as nt
from common import ollama_post
from step2_embed_text import embed
from t4_run_texture_zsl import add_args, fit_and_embed, load_features

MODELS = ["gemma3:1b", "qwen3:1.7b", "llama3.2:3b", "gemma3:4b", "qwen3:4b-instruct"]
PROMPT = (
    "You are a materials inspection expert. The attached grayscale close-up of a hot-rolled steel "
    "strip surface shows a '{name}' defect. In 1-2 sentences, describe how the defect looks in this "
    "image (texture, shape, orientation, contrast, extent). Describe appearance only. This is "
    "variation #{k} of {n}: use different wording and emphasis from the other variations. "
    "Output only the description."
)
OUT = Path("new_results") / "ref"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)
    (Path("new_results") / "ref_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def png64(path):
    from PIL import Image
    b = io.BytesIO()
    Image.open(path).convert("RGB").save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def describe(path, model, names, keys, refs, per_image, seed0):
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for c, (name, key) in enumerate(zip(names, keys)):
        if out.get(key):
            continue
        texts, n = [], len(refs[c]) * per_image
        for i, f in enumerate(refs[c]):
            img = png64(f)
            for j in range(per_image):
                k = i * per_image + j + 1
                r = ollama_post("/api/generate", {
                    "model": model, "prompt": PROMPT.format(name=name, k=k, n=n), "images": [img],
                    "stream": False, "think": False,
                    "options": {"temperature": 0.9, "seed": seed0 + k, "num_predict": 120}})
                d = " ".join(re.sub(r"<think>.*?</think>", "", r.get("response", ""), flags=re.S).split())
                if d:
                    texts.append(d)
                print(f"  {path.stem}: class {c + 1}/{len(keys)}, description {k}/{n}", flush=True)
        if not texts:
            raise SystemExit(f"{model} returned no text for {name}")
        out[key] = texts
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", required=True)
    ap.add_argument("--vision", default="gemma3:4b")
    ap.add_argument("--refs", type=int, default=5)
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, names, keys = nt.load_second(a.second)
    files = sorted(p for p in Path(a.second).rglob("*")
                   if p.suffix.lower() in {".bmp", ".jpg", ".jpeg", ".png"})

    # 1) all descriptions first, so that Ollama is finished before training starts
    draws = []
    for d in range(a.draws):
        rng = np.random.RandomState(100 + d)
        idx = [sorted(rng.choice(np.where(y == c)[0], a.refs, replace=False)) for c in range(len(keys))]
        test = np.ones(len(y), bool)
        test[np.concatenate(idx)] = False
        (OUT / f"ref_images_draw{d + 1}.txt").write_text(
            "\n".join(str(files[i]) for c in idx for i in c), encoding="utf-8")
        desc = describe(OUT / f"desc_draw{d + 1}.json", a.vision, names, keys,
                        [[files[i] for i in c] for c in idx], a.per_image, 5000 + 100 * d)
        draws.append((test, {k: np.asarray(embed(desc[k])) for k in keys}, desc))

    ap4 = argparse.ArgumentParser()
    add_args(ap4)
    t4 = ap4.parse_args([])
    t4.align = False
    Xd, yd, textures, _, _ = load_features(t4)
    sets = {m: nt.text_set(m, 1, textures, "second", names, keys) for m in MODELS}
    sets["pooled"] = tuple({k: np.concatenate([sets[m][side][k] for m in MODELS]) for k in ks}
                           for side, ks in ((0, textures), (1, keys)))
    same_writer = sets[a.vision][1] if a.vision in sets else None

    say("X-SDD, reference images removed from the test set; accuracy and P@50 (%), no test-set statistics")
    say(f"{a.refs} reference images per class, {a.draws} draws, {a.seeds} seeds; vision model {a.vision}")
    say("texture source | defect text | acc | sd across draws | P@50")
    for source, (tex, own) in sets.items():
        for label in ("same LLM, from name", f"{a.vision}, from name", f"{a.vision}, from reference images"):
            if "from name" in label and label.startswith(a.vision) and same_writer is None:
                continue
            res = []
            for test, vis, _ in draws:
                dfx = own if label.startswith("same") else vis if "reference" in label else same_writer
                Dd, Pd, Pn = nt.anchors(tex, dfx, textures, keys)
                r = []
                for seed in range(a.seeds):
                    Z = fit_and_embed(Xd, yd, X.astype(np.float64), Dd, Pd, seed, t4)
                    six, _, p50 = nt.metrics((Z @ Pn.T).numpy()[test], y[test])
                    r.append((six, p50))
                res.append(np.mean(r, 0))
            res = 100 * np.array(res)
            say(f"{source} | {label} | {res[:, 0].mean():.1f} | {res[:, 0].std():.1f} | {res[:, 1].mean():.1f}")

    say("\nFirst description per class, draw 1:")
    for k in keys:
        say(f"{k}: {draws[0][2][k][0]}")
    say("\nfinished")


if __name__ == "__main__":
    main()
