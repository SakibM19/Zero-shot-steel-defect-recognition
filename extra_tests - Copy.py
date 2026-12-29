"""Extra robustness tests (no test-set statistics). Run from the project folder.

  python extra_tests.py --parts embedder --neu NEU --second XSDD
  python extra_tests.py --parts backbone --neu NEU --second XSDD --dtd DTD
  python extra_tests.py --parts clip     --neu NEU --second XSDD
Optional: --third FOLDER (one sub-folder per defect class, folder name = class name).

embedder: same descriptions, four different text embedding models (ollama pull them first).
backbone: same text, four different ImageNet image models.
clip:     CLIP with an ensemble of prompts, a stronger baseline than one prompt.
Output: new_results/extra_<part>.txt. Finished rows are saved, so a stopped run resumes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import new_tests as nt
from common import CLASSES, PRETTY, list_images, ollama_post
from t4_run_texture_zsl import add_args, fit_and_embed

MODELS = ["gemma3:1b", "qwen3:1.7b", "llama3.2:3b", "gemma3:4b", "qwen3:4b-instruct"]
EMBEDDERS = ["nomic-embed-text", "mxbai-embed-large", "bge-m3", "all-minilm"]
BACKBONES = ["mobilenet_v3_large", "resnet50", "efficientnet_b0", "convnext_tiny"]
TEMPLATES = [
    "a grayscale photo of {} defect on a steel surface",
    "a photo of {} on a hot-rolled steel strip",
    "a close-up image of a {} defect in rolled steel",
    "an industrial inspection image showing {}",
    "a metal surface with {}",
    "{}",
]
OUT = Path("new_results")
CACHE = OUT / "extra"
IMG = {".bmp", ".jpg", ".jpeg", ".png"}


class Report:
    def __init__(self, part):
        self.txt, self.js = OUT / f"extra_{part}.txt", CACHE / f"rows_{part}.json"
        self.rows = json.loads(self.js.read_text(encoding="utf-8")) if self.js.exists() else {}
        self.lines = []

    def say(self, s=""):
        print(s, flush=True)
        self.lines.append(s)
        self.txt.write_text("\n".join(self.lines), encoding="utf-8")

    def row(self, key, compute):
        if key not in self.rows:
            self.rows[key] = compute()
            self.js.write_text(json.dumps(self.rows), encoding="utf-8")
        self.say(f"{key} | {self.rows[key]}")


def targets(a):
    """{name: (files, y, readable class names, class keys)}"""
    items = list_images(a.neu)
    out = {"neu": ([Path(p) for p, _ in items], np.array([c for _, c in items]), PRETTY, CLASSES)}
    for name, root in (("second", a.second), ("third", a.third)):
        if not root:
            continue
        files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG)
        if not files:
            raise SystemExit(f"no images found in {root}")
        keys = sorted({p.parent.name for p in files})
        y = np.array([keys.index(p.parent.name) for p in files])
        out[name] = (files, y, [k.replace("_", " ").replace("-", " ") for k in keys], keys)
    for name, (files, y, names, _) in out.items():
        print(f"{name}: {len(files)} images, {len(names)} classes: {names}")
    return out


def backbone_features(arch, tag, files, gray=False):
    path = CACHE / f"feat_{arch}_{tag}.npz"
    if path.exists():
        z = np.load(path)
        if [str(p) for p in z["paths"]] == [str(p) for p in files]:
            return z["X"].astype(np.float32)
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from torchvision import models
    from step3_extract_features import features
    m = getattr(models, arch)(weights="IMAGENET1K_V1").eval()
    if arch == "resnet50":
        m.fc = torch.nn.Identity()
    elif arch == "efficientnet_b0":
        m.classifier = torch.nn.Identity()
    elif arch == "convnext_tiny":
        m.classifier = torch.nn.Sequential(m.classifier[0], m.classifier[1])
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    X = []
    with torch.no_grad():
        for i in range(0, len(files), 64):
            imgs = [Image.open(p) for p in files[i:i + 64]]
            x = torch.stack([tf((im.convert("L") if gray else im).convert("RGB")) for im in imgs])
            X.append((features(m, x) if arch.startswith("mobilenet") else m(x)).numpy())
            print(f"  {arch} {tag} {min(i + 64, len(files))}/{len(files)}", end="\r")
    print()
    X = np.concatenate(X)
    np.savez(path, X=X, paths=np.array([str(p) for p in files]))
    return X.astype(np.float32)


def desc_file(kind, model, gen):
    """Where the stored descriptions of one model and set live. kind: dtd, neu, second, third."""
    tag = nt.tag_of(model)
    if gen == 1 and kind == "dtd":
        return Path("texture_descriptions") / f"{tag}.json"
    if gen == 1 and kind == "neu":
        return Path("descriptions") / f"{tag}.json"
    return OUT / f"gen{gen}" / f"desc_{kind}_{tag}.json"


def other_embed(embedder, kind, model, gen, keys):
    path = CACHE / f"emb_{nt.tag_of(embedder)}_{kind}_{nt.tag_of(model)}_{gen}.npz"
    if not path.exists():
        desc = json.loads(desc_file(kind, model, gen).read_text(encoding="utf-8"))
        arrays = {}
        for k in keys:
            r = ollama_post("/api/embed", {"model": embedder, "input": desc[k], "truncate": True})
            arrays[k] = np.array(r["embeddings"], dtype=np.float32)
        np.savez(path, **arrays)
    z = np.load(path)
    return {k: z[k] for k in keys}


def pooled(sets, textures, keys):
    return tuple({k: np.concatenate([s[side][k] for s in sets]) for k in ks}
                 for side, ks in ((0, textures), (1, keys)))


def evaluate(Xd, yd, X, y, text_sets, textures, keys, seeds, t4):
    """text_sets: one (texture embeddings, defect embeddings) pair per description set."""
    res = []
    for tex, dfx in text_sets:
        Dd, Pd, Pn = nt.anchors(tex, dfx, textures, keys)
        r = []
        for seed in range(seeds):
            Z = fit_and_embed(Xd, yd, X.astype(np.float64), Dd, Pd, seed, t4)
            six, two, p50 = nt.metrics((Z @ Pn.T).numpy(), y)
            r.append((six, two, p50))
        res.append(np.mean(r, 0))
    res = 100 * np.array(res)
    return (f"acc {res[:, 0].mean():.1f} (sd {res[:, 0].std():.1f}) | two-way {res[:, 1].mean():.1f} "
            f"| P@50 {res[:, 2].mean():.1f} | {len(res)} sets")


def head_tests(a, part):
    rep = Report(part)
    fd = np.load("features_dtd.npz")
    textures, yd = [str(c) for c in fd["classes"]], fd["y"]
    ap = argparse.ArgumentParser()
    add_args(ap)
    t4 = ap.parse_args([])
    t4.align = False
    tg = targets(a)

    # nomic descriptions and embeddings first (cached; generates them for a new dataset)
    nomic = {}
    for name, (_, _, names, keys) in tg.items():
        for g in range(1, a.gens + 1):
            for m in MODELS:
                nomic[name, m, g] = nt.text_set(m, g, textures, name, names, keys)

    if part == "backbone":
        if not a.dtd:
            raise SystemExit("--parts backbone needs --dtd")
        root = Path(a.dtd)
        img = root / "images" if (root / "images").is_dir() else root
        dtd_files = [p for c in textures for p in sorted((img / c).iterdir()) if p.suffix.lower() in IMG]
        assert len(dtd_files) == len(yd), "DTD folder does not match features_dtd.npz"

    variants = BACKBONES if part == "backbone" else EMBEDDERS
    rep.say(f"{part} test: inductive, {a.gens} description sets, {a.seeds} seeds")
    rep.say("image model or embedder | dataset | text source | results (%)")
    for v in variants:
        for name, (files, y, names, keys) in tg.items():
            if part == "backbone":
                Xd = backbone_features(v, "dtd", dtd_files, gray=True)
                X = backbone_features(v, name, files)
            else:
                Xd = fd["X"].astype(np.float32)
                X = backbone_features("mobilenet_v3_large", name, files)

            def text(m, g):
                if part == "backbone" or v == "nomic-embed-text":
                    return nomic[name, m, g]
                return (other_embed(v, "dtd", m, g, textures), other_embed(v, name, m, g, keys))

            for source in MODELS + ["pooled"]:
                def compute():
                    sets = [pooled([text(m, g) for m in MODELS], textures, keys) if source == "pooled"
                            else text(source, g) for g in range(1, a.gens + 1)]
                    return evaluate(Xd, yd, X, y, sets, textures, keys, a.seeds, t4)
                rep.row(f"{v} | {name} | {source} | seeds={a.seeds} gens={a.gens}", compute)

            def one_shot():
                S = np.zeros((len(y), len(keys)))
                acc = [nt.few_shot(S, X, y, 1, d, False)["image_prototype"] for d in range(10)]
                return f"acc {100 * np.mean(acc):.1f} (1 labelled image per class, 10 draws, no text)"
            rep.row(f"{v} | {name} | labelled", one_shot)
    rep.say("finished")


def clip_test(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    rep = Report("clip")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    rep.say("CLIP ViT-B/32 | dataset | prompts | results (%)")
    for name, (files, y, names, keys) in targets(a).items():
        X = []
        with torch.no_grad():
            dummy = proc(text=["x"], return_tensors="pt")
            for i in range(0, len(files), 32):
                px = proc(images=[Image.open(p).convert("RGB") for p in files[i:i + 32]],
                          return_tensors="pt")["pixel_values"]
                X.append(F.normalize(model(**dummy, pixel_values=px).image_embeds, dim=1))
                print(f"  {name} images {min(i + 32, len(files))}/{len(files)}", end="\r")
            X = torch.cat(X)
            blank = torch.zeros(1, 3, 224, 224)

            def anchor(templates, n):
                t = proc(text=[s.format(n) for s in templates], return_tensors="pt", padding=True)
                e = F.normalize(model(**t, pixel_values=blank).text_embeds, dim=1)
                return F.normalize(e.mean(0), dim=0)

            for label, temps in (("one prompt", TEMPLATES[:1]), ("ensemble of 6", TEMPLATES)):
                P = torch.stack([anchor(temps, n) for n in names])
                six, two, p50 = nt.metrics((X @ P.T).numpy(), y)
                rep.say(f"{name} | {label} | acc {100 * six:.1f} | two-way {100 * two:.1f} | P@50 {100 * p50:.1f}")
    rep.say("finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True, choices=["embedder", "backbone", "clip"])
    ap.add_argument("--neu", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--third")
    ap.add_argument("--dtd")
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        clip_test(a) if part == "clip" else head_tests(a, part)


if __name__ == "__main__":
    main()
