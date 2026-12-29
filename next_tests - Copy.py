"""Four follow-up tests. Run from the project folder (the one that holds new_tests.py).

  python next_tests.py --neu "E:\\path\\to\\NEU" --second "E:\\path\\to\\X-SDD\\datas" --quick
  python next_tests.py --neu "E:\\path\\to\\NEU" --second "E:\\path\\to\\X-SDD\\datas"

  figure  one sample image per class (the first file of each class, not hand-picked)
  clip    CLIP ViT-B/32 on NEU and X-SDD, single prompt and the LLM descriptions
  hand    X-SDD with appearance descriptions you write in handdesc_xsdd.txt
  sweep   text weight from 0 to 1 with 1 and 5 labelled images, and a text-initialised classifier

Choose parts with --parts, e.g. --parts figure clip. Ollama must be running for "hand".
Output: new_results/next_summary.txt, new_results/samples.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import CLASSES, PRETTY, list_images

OUT = Path("new_results")
IMG = {".bmp", ".jpg", ".jpeg", ".png"}
PROMPT1 = "a grayscale photo of {} defect on a steel surface"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)
    OUT.mkdir(exist_ok=True)
    (OUT / "next_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def norm_name(s):
    return " ".join(s.lower().replace("_", " ").replace("-", " ").split())


def second_files(root):
    """Same file order and class order as new_tests.load_second."""
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG)
    if not files:
        sys.exit(f"no images found in {root}")
    keys = sorted({p.parent.name for p in files})
    return files, np.array([keys.index(p.parent.name) for p in files]), keys


def neu_files(root):
    items = list_images(root)
    if not items:
        sys.exit(f"no NEU images found in {root}")
    return [Path(p) for p, _ in items], np.array([c for _, c in items]), PRETTY


def read_hand(path, keys):
    if not Path(path).exists():
        sys.exit(f"{path} not found")
    found, cur = {}, None
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            cur = norm_name(s[1:-1])
            found[cur] = []
        elif cur:
            found[cur].append(s)
    empty = [k for k in keys if not found.get(norm_name(k))]
    if empty:
        sys.exit(f"{path}: write at least one sentence under each of: {empty}")
    return {k: found[norm_name(k)] for k in keys}


def figure(neu, second):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for title, (files, y, names) in (("NEU", neu_files(neu)), ("X-SDD", second_files(second))):
        rows.append((title, [(names[c], files[int(np.where(y == c)[0][0])]) for c in range(len(names))]))
    S, G, H = 200, 10, 70
    cols = max(len(r[1]) for r in rows)
    canvas = Image.new("RGB", (cols * (S + G), len(rows) * (S + H + 34)), "white")
    d = ImageDraw.Draw(canvas)
    for i, (title, cells) in enumerate(rows):
        top = i * (S + H + 34)
        d.text((0, top + 4), title, fill="black", font=font)
        for j, (name, f) in enumerate(cells):
            x = j * (S + G)
            canvas.paste(Image.open(f).convert("RGB").resize((S, S)), (x, top + 34))
            text, row = "", 0
            for word in norm_name(name).split():
                if d.textlength((text + " " + word).strip(), font=font) > S and text:
                    d.text((x, top + S + 38 + 22 * row), text, fill="black", font=font)
                    text, row = word, row + 1
                else:
                    text = (text + " " + word).strip()
            d.text((x, top + S + 38 + 22 * row), text, fill="black", font=font)
    canvas.save(OUT / "samples.png")
    say(f"figure saved: {OUT / 'samples.png'}")


def clip(neu, second, models, gens):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from new_tests import metrics, tag_of

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def text_emb(texts):
        t = proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
        px = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            e = model(**t, pixel_values=px).text_embeds
        return F.normalize(e, dim=1)

    say("\nCLIP: target | text | accuracy | P@50 (sd across description sets)")
    for target, (files, y, names) in (("neu", neu_files(neu)), ("second", second_files(second))):
        keys = CLASSES if target == "neu" else names
        cache = OUT / f"clip_{target}.npz"
        if cache.exists() and len(np.load(cache)["X"]) == len(files):
            X = np.load(cache)["X"]
        else:
            feats = []
            dummy = proc(text=["x"], return_tensors="pt")
            with torch.no_grad():
                for i in range(0, len(files), 32):
                    px = proc(images=[Image.open(p).convert("RGB") for p in files[i:i + 32]],
                              return_tensors="pt")["pixel_values"]
                    feats.append(F.normalize(model(**dummy, pixel_values=px).image_embeds, dim=1).numpy())
                    print(f"  {target} images {min(i + 32, len(files))}/{len(files)}", end="\r")
            X = np.concatenate(feats)
            np.savez(cache, X=X)
        X = torch.tensor(X)

        six, _, p50 = metrics((X @ text_emb([PROMPT1.format(norm_name(n)) for n in names]).T).numpy(), y)
        say(f"{target} | one prompt | {100 * six:.1f} | {100 * p50:.1f}")
        for m in models + ["pooled"]:
            res = []
            for g in range(1, gens + 1):
                desc = {}
                for one in (models if m == "pooled" else [m]):
                    f = (Path("descriptions") / f"{tag_of(one)}.json" if target == "neu" and g == 1
                         else OUT / f"gen{g}" / f"desc_{target}_{tag_of(one)}.json")
                    if not f.exists():
                        break
                    for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                        desc.setdefault(k, []).extend(v)
                else:
                    P = F.normalize(torch.stack([text_emb(desc[k]).mean(0) for k in keys]), dim=1)
                    six, _, p50 = metrics((X @ P.T).numpy(), y)
                    res.append((six, p50))
                    continue
                say(f"  missing {f}, set {g} skipped")
            if res:
                r = 100 * np.array(res)
                say(f"{target} | {m} | {r[:, 0].mean():.1f} | {r[:, 1].mean():.1f}  "
                    f"(sd {r[:, 0].std():.1f}, {len(res)} sets)")


def prepare(a):
    """Load features and the helpers of new_tests (needs torch)."""
    import new_tests as nt
    from t4_run_texture_zsl import add_args, fit_and_embed, load_features
    ap = argparse.ArgumentParser()
    add_args(ap)
    t4 = ap.parse_args([])
    t4.align = False
    Xd, yd, textures, Xn, yn = load_features(t4)
    X2, y2, names2, keys2 = nt.load_second(a.second)
    targets = {"neu": (Xn, yn, PRETTY, CLASSES), "second": (X2, y2, names2, keys2)}
    return nt, fit_and_embed, t4, Xd, yd, textures, targets


def hand(a, models, seeds):
    from step2_embed_text import embed
    nt, fit_and_embed, t4, Xd, yd, textures, targets = prepare(a)
    X, y, names, keys = targets["second"]
    H = {k: embed(v) for k, v in read_hand(a.hand, keys).items()}

    say("\nX-SDD, names-only LLM text vs your text (texture text and seeds identical; first set)")
    say("texture source | defect text | acc no-statistics | P@50 | acc with statistics")
    sets = {m: nt.text_set(m, 1, textures, "second", names, keys) for m in models}
    sets["pooled"] = tuple({k: np.concatenate([sets[m][side][k] for m in models]) for k in ks}
                           for side, ks in ((0, textures), (1, keys)))
    for source, (tex, llm) in sets.items():
        for label, dfx in (("LLM", llm), ("yours", H)):
            Dd, Pd, Pn = nt.anchors(tex, dfx, textures, keys)
            res = []
            for seed in range(seeds):
                V = nt.variants(X, Xd, seed)
                Z = fit_and_embed(Xd, yd, np.concatenate([V["source_only"], V["transductive"]]),
                                  Dd, Pd, seed, t4)
                S = (Z @ Pn.T).numpy()
                i6, _, i50 = nt.metrics(S[:len(y)], y)
                res.append((i6, i50, nt.metrics(S[len(y):], y)[0]))
            r = 100 * np.array(res)
            say(f"{source} | {label} | {r[:, 0].mean():.1f} +- {r[:, 0].std():.1f} | "
                f"{r[:, 1].mean():.1f} | {r[:, 2].mean():.1f}")


def sweep(a, models, gens, seeds, draws):
    import torch
    import torch.nn.functional as F
    nt, fit_and_embed, t4, Xd, yd, textures, targets = prepare(a)
    weights = [i / 10 for i in range(11)]

    def classifier(Ztr, ytr, Zte, init):
        W = init.clone().requires_grad_(True)
        opt = torch.optim.Adam([W], lr=0.01)
        for _ in range(100):
            loss = F.cross_entropy(20 * Ztr @ W.T, ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (Zte @ W.T).argmax(1).numpy()

    def z(s):
        return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)

    fuse, init = {}, {}
    total = len(targets) * gens * (len(models) + 1) * seeds
    done, start = 0, time.time()
    for g in range(1, gens + 1):
        for target, (X, y, names, keys) in targets.items():
            U = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            sets = {m: nt.text_set(m, g, textures, target, names, keys) for m in models}
            sets["pooled"] = tuple({k: np.concatenate([sets[m][side][k] for m in models]) for k in ks}
                                   for side, ks in ((0, textures), (1, keys)))
            for source, (tex, dfx) in sets.items():
                Dd, Pd, Pn = nt.anchors(tex, dfx, textures, keys)
                for seed in range(seeds):
                    Z = fit_and_embed(Xd, yd, X.astype(np.float64), Dd, Pd, seed, t4)  # no test statistics
                    S = (Z @ Pn.T).numpy()
                    for k in nt.SHOTS:
                        for draw in range(draws):
                            rng = np.random.RandomState(draw)  # same labelled images as new_tests
                            tr = np.concatenate([rng.permutation(np.where(y == c)[0])[:k]
                                                 for c in range(len(keys))])
                            te = np.setdiff1d(np.arange(len(y)), tr)
                            P = np.stack([U[tr[y[tr] == c]].mean(0) for c in range(len(keys))])
                            P /= np.linalg.norm(P, axis=1, keepdims=True)
                            img, txt = z(U[te] @ P.T), z(S[te])
                            acc = [((w * txt + (1 - w) * img).argmax(1) == y[te]).mean() for w in weights]
                            fuse.setdefault((target, source, k), []).append(acc)
                            ytr = torch.tensor(y[tr])
                            for label, W0 in (("from text", Pn), ("from zero", torch.zeros_like(Pn))):
                                pred = classifier(Z[tr], ytr, Z[te], W0)
                                init.setdefault((target, source, k, label), []).append((pred == y[te]).mean())
                    done += 1
                    left = (time.time() - start) / done * (total - done) / 60
                    print(f"  sweep {done}/{total}, about {left:.0f} min left", flush=True)

    say("\nTEXT WEIGHT SWEEP (accuracy, %): target | text | images per class | weight 0.0 to 1.0")
    for key, v in fuse.items():
        say(" | ".join(map(str, key)) + " | " + " ".join(f"{100 * x:.1f}" for x in np.mean(v, 0)))
    say("\nCLASSIFIER ON HEAD OUTPUTS: target | text | images per class | start | accuracy")
    for key, v in init.items():
        say(" | ".join(map(str, key)) + f" | {100 * np.mean(v):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neu", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--hand", default="handdesc_xsdd.txt")
    ap.add_argument("--parts", nargs="+", default=["figure", "clip", "hand", "sweep"])
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="1 set, 1 seed, 1 draw: checks that everything runs")
    a = ap.parse_args()
    models = ["gemma3:1b", "qwen3:1.7b", "llama3.2:3b", "gemma3:4b", "qwen3:4b-instruct"]
    gens, seeds, draws = (1, 1, 1) if a.quick else (a.gens, 5, 10)

    # check everything that can be checked before any long work
    n_neu, (_, _, keys2) = len(neu_files(a.neu)[0]), second_files(a.second)
    say(f"NEU {n_neu} images | second dataset classes: {keys2}" + ("  [QUICK RUN, not for the paper]" if a.quick else ""))
    if "hand" in a.parts:
        read_hand(a.hand, keys2)

    if "figure" in a.parts:
        figure(a.neu, a.second)
    if "clip" in a.parts:
        clip(a.neu, a.second, models, gens)
    if "hand" in a.parts:
        hand(a, models, seeds)
    if "sweep" in a.parts:
        sweep(a, models, gens, seeds, draws)
    say("\nfinished")


if __name__ == "__main__":
    main()
