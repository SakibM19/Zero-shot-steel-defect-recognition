"""New robustness tests for the paper, built on the original scripts (which are not changed).

Put this file in the folder that holds t4_run_texture_zsl.py and your results
(embeds/, embeds_dtd/, features.npz, features_dtd.npz).

  1. Reproduce (minutes, uses your saved files only):
       python new_tests.py --gens 1
  2. Variation between description generations (long, needs Ollama; safe to stop and restart):
       python new_tests.py --gens 5
  3. Second steel dataset (one folder per defect class), only after settings are final:
       python new_tests.py --gens 5 --second "E:\\path\\to\\dataset"

Generation 1 is your saved descriptions. Later generations use the same prompts with new seeds.
Output: new_results/zeroshot.csv, fewshot.csv, summary.txt
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, PRETTY, ollama_post
from step1_gen_descriptions import PROMPT as DEFECT_PROMPT
from step2_embed_text import embed
from step3_extract_features import build_backbone, features
from t1_gen_texture_descriptions import PROMPT as TEXTURE_PROMPT
from t4_run_texture_zsl import add_args, fit_and_embed, load_features
from t6_supervised_reference import fit_eval

MODELS = ["gemma3:1b", "qwen3:1.7b", "llama3.2:3b", "gemma3:4b", "qwen3:4b-instruct"]
OUT = Path("new_results")
SUBSETS = (12, 30, 60, 150)  # unlabelled target images used for feature statistics
SHOTS, DRAWS = (1, 5), 10    # same labelled draws as t6
WEIGHT = 0.5                 # text weight in few-shot fusion. Fixed; do not tune on test data.


def tag_of(model):
    return model.replace(":", "_").replace("/", "_")


def generate(path, model, names, keys, prompt, n, seed0, num_predict):
    """One description set. Saved after every class, so a stopped run resumes."""
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name, key in zip(names, keys):
        if out.get(key):
            continue
        texts = []
        for k in range(1, n + 1):
            r = ollama_post("/api/generate", {
                "model": model, "prompt": prompt.format(name=name, hide="", k=k, n=n),
                "stream": False, "think": False,
                "options": {"temperature": 0.9, "seed": seed0 + k, "num_predict": num_predict}})
            d = " ".join(re.sub(r"<think>.*?</think>", "", r.get("response", ""), flags=re.S).split())
            if d:
                texts.append(d)
        if not texts:
            sys.exit(f"{model} returned no text for {name}")
        out[key] = texts
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  {path.name} gen {path.parent.name}: {len(out)}/{len(keys)} {name}")
    return out


def cached_embed(path, make_descriptions, keys):
    if not path.exists():
        desc = make_descriptions()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{k: embed(desc[k]) for k in keys})
    z = np.load(path)
    return {k: z[k] for k in keys}


def text_set(model, gen, textures, target, names, keys):
    """Return ({texture: emb}, {defect class: emb}) for one model and one generation."""
    tag, d = tag_of(model), OUT / f"gen{gen}"
    if gen == 1:
        tex = {k: np.load(f"embeds_dtd/{tag}.npz")[k] for k in textures}
    else:
        tex = cached_embed(d / f"emb_dtd_{tag}.npz", lambda: generate(
            d / f"desc_dtd_{tag}.json", model, textures, textures, TEXTURE_PROMPT, 6,
            3000 + 10000 * (gen - 1), 110), textures)
    if gen == 1 and target == "neu":
        dfx = {k: np.load(f"embeds/{tag}.npz")[k] for k in keys}
    else:
        dfx = cached_embed(d / f"emb_{target}_{tag}.npz", lambda: generate(
            d / f"desc_{target}_{tag}.json", model, names, keys, DEFECT_PROMPT, 10,
            1000 + 10000 * (gen - 1), 120), keys)
    return tex, dfx


def anchors(tex, dfx, textures, keys):
    """Same steps as t4.build(--center), for any set of defect classes."""
    Dd = [F.normalize(torch.tensor(tex[c]), dim=1) for c in textures]
    Dn = [F.normalize(torch.tensor(dfx[c]), dim=1) for c in keys]
    m = torch.cat(Dd + Dn).mean(0, keepdim=True)
    Dd = [F.normalize(d - m, dim=1) for d in Dd]
    Dn = [F.normalize(d - m, dim=1) for d in Dn]
    Pd = F.normalize(torch.stack([d.mean(0) for d in Dd]), dim=1)
    Pn = F.normalize(torch.stack([d.mean(0) for d in Dn]), dim=1)
    return Dd, Pd, Pn


def metrics(S, y):
    n = S.shape[1]
    six = float((S.argmax(1) == y).mean())
    two = []
    for i in range(n):
        for j in range(i + 1, n):
            idx = (y == i) | (y == j)
            two.append((np.where(S[idx, i] >= S[idx, j], i, j) == y[idx]).mean())
    p50 = [(y[np.argsort(-S[:, c])[:50]] == c).mean() for c in range(n)]
    return six, float(np.mean(two)), float(np.mean(p50))


def variants(X, Xd, seed):
    """Target images standardised in several ways, expressed so that t4's --no-align path applies it."""
    mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
    rng = np.random.RandomState(seed)
    refs = {"transductive": X}
    for k in SUBSETS:
        refs[f"subset_{k}"] = X[rng.choice(len(X), min(k, len(X)), replace=False)]
    out = {"source_only": X.astype(np.float64)}
    for name, ref in refs.items():
        z = (X - ref.mean(0)) / (ref.std(0) + 1e-6)
        out[name] = z.astype(np.float64) * sd + mu
    return out


def load_second(root):
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".bmp", ".jpg", ".jpeg", ".png"})
    if not files:
        sys.exit(f"no images found in {root}")
    keys = sorted({p.parent.name for p in files})
    y = np.array([keys.index(p.parent.name) for p in files])
    names = [k.replace("_", " ").replace("-", " ") for k in keys]
    print(f"second dataset: {len(files)} images, classes {keys}, counts {np.bincount(y).tolist()}")
    cache = OUT / "features_second.npz"
    if cache.exists():
        z = np.load(cache)
        if [str(p) for p in z["paths"]] == [str(p) for p in files]:
            return z["X"].astype(np.float32), y, names, keys
    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    net = build_backbone("large")
    X = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in files[i:i + 64]])
            X.append(features(net, x).numpy())
            print(f"  features {min(i + 64, len(files))}/{len(files)}", end="\r")
    X = np.concatenate(X)
    np.savez(cache, X=X, paths=np.array([str(p) for p in files]))
    return X.astype(np.float32), y, names, keys


def linear_probe(Xtr, ytr, Xte, yte, n, seed):
    """t6.fit_eval itself for 6 classes; the same recipe for other class counts."""
    if n == 6:
        return fit_eval(Xtr, ytr, Xte, yte, seed=seed)
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    B = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    lin = torch.nn.Linear(A.shape[1], n)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(200):
        loss = F.cross_entropy(lin(A), torch.tensor(ytr))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (lin(B).argmax(1).numpy() == yte).mean()


def few_shot(S, X, y, k, draw, linear):
    n = S.shape[1]
    rng = np.random.RandomState(draw)
    tr = np.concatenate([rng.permutation(np.where(y == c)[0])[:k] for c in range(n)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    U = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    P = np.stack([U[tr[y[tr] == c]].mean(0) for c in range(n)])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    img = U[te] @ P.T

    def z(a):
        return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)

    res = {"image_prototype": (img.argmax(1) == y[te]).mean(),
           "image_plus_text": ((WEIGHT * z(S[te]) + (1 - WEIGHT) * z(img)).argmax(1) == y[te]).mean()}
    if linear:
        res["linear_probe"] = linear_probe(X[tr], y[tr], X[te], y[te], n, draw)
    return res


def summarise(rows, cols, value):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[c] for c in cols), {}).setdefault(r["gen"], []).append(r[value])
    lines = []
    for key, by_gen in groups.items():
        means = [np.mean(v) for v in by_gen.values()]
        seed_sd = np.mean([np.std(v) for v in by_gen.values()])
        lines.append(f"{' | '.join(map(str, key)):62s} {100 * np.mean(means):5.1f}   "
                     f"generations sd {100 * np.std(means):4.1f}   seeds sd {100 * seed_sd:4.1f}")
    return lines


def save(name, rows):
    if rows:
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--gens", type=int, default=1)
    ap.add_argument("--second", help="second steel dataset, one folder per class")
    add_args(ap)
    a = ap.parse_args()
    a.align = False  # fit_and_embed then applies DTD statistics; variants() supplies the others

    need = [a.dtd_features, a.neu_features] + [f"{d}/{tag_of(m)}.npz" for m in a.models
                                              for d in ("embeds", "embeds_dtd")]
    missing = [p for p in need if not Path(p).exists()]
    if missing:
        sys.exit("Missing files (run this from your project folder, or rebuild them with "
                 "step1/step2/step3 and t1/t2/t3):\n  " + "\n  ".join(missing))
    OUT.mkdir(exist_ok=True)

    Xd, yd, textures, Xn, yn = load_features(a)
    print(f"DTD {len(yd)} images, {len(textures)} classes | NEU {len(yn)} images")
    targets = {"neu": (Xn, yn, PRETTY, CLASSES)}
    if a.second:
        targets["second"] = load_second(a.second)

    zero, few = [], []
    for gen in range(1, a.gens + 1):
        for target, (X, y, names, keys) in targets.items():
            sets = {m: text_set(m, gen, textures, target, names, keys) for m in a.models}
            if len(a.models) > 1:  # pooled, as with "a+b" tags in t4
                sets["pooled"] = tuple({k: np.concatenate([sets[m][side][k] for m in a.models])
                                        for k in ks} for side, ks in ((0, textures), (1, keys)))
            for source, (tex, dfx) in sets.items():
                Dd, Pd, Pn = anchors(tex, dfx, textures, keys)
                for seed in range(a.seeds):
                    V = variants(X, Xd, seed)
                    Z = fit_and_embed(Xd, yd, np.concatenate(list(V.values())), Dd, Pd, seed, a)
                    S_all = (Z @ Pn.T).numpy()
                    for i, norm in enumerate(V):
                        S = S_all[i * len(y):(i + 1) * len(y)]
                        six, two, p50 = metrics(S, y)
                        zero.append(dict(target=target, source=source, gen=gen, seed=seed, norm=norm,
                                         acc=six, acc_pairs=two, p_at_50=p50))
                    S_src = S_all[:len(y)]  # source_only is first: no test statistics used
                    for k in SHOTS:
                        # image-only and linear results do not depend on text: compute once
                        first = not any(r["target"] == target and r["k"] == k for r in few)
                        for draw in range(DRAWS):
                            for method, acc in few_shot(S_src, X, y, k, draw, first).items():
                                only_image = method != "image_plus_text"
                                if only_image and not first:
                                    continue
                                few.append(dict(target=target, source="(no text)" if only_image else source,
                                                gen=gen, seed=seed, draw=draw, k=k, method=method,
                                                acc=float(acc)))
                print(f"gen {gen} | {target} | {source} done")
                save("zeroshot.csv", zero)
                save("fewshot.csv", few)

    text = ["ZERO-SHOT ACCURACY: target | text | normalisation"]
    text += summarise(zero, ("target", "source", "norm"), "acc")
    text += ["", "PRECISION@50: target | text | normalisation"]
    text += summarise(zero, ("target", "source", "norm"), "p_at_50")
    text += ["", "FEW-SHOT: target | text | images per class | method"]
    text += summarise(few, ("target", "source", "k", "method"), "acc")
    (OUT / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n".join([""] + text))


if __name__ == "__main__":
    main()
