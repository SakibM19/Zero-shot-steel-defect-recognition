"""Shared helpers: class names, dataset loading, Ollama HTTP calls."""
import json
import re
import urllib.request
from pathlib import Path

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
PRETTY = ["crazing", "inclusion", "patches", "pitted surface", "rolled-in scale", "scratches"]
ABBR = {"cr": 0, "in": 1, "pa": 2, "ps": 3, "rs": 4, "sc": 5}  # NEU-CLS filename prefixes
IMG_EXT = {".bmp", ".jpg", ".jpeg", ".png"}
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"


def infer_class(path):
    """Class index from a NEU image path (works for NEU-CLS and NEU-DET naming), else None."""
    p = Path(path)
    stem = p.stem.lower()
    for i, c in enumerate(CLASSES):
        if stem.startswith(c):
            return i
    m = re.match(r"([a-z]+)[_\-]?\d", stem)
    if m and m.group(1) in ABBR:
        return ABBR[m.group(1)]
    par = p.parent.name.lower().replace(" ", "_").replace("-", "_")
    for i, c in enumerate(CLASSES):
        if par == c.replace("-", "_"):
            return i
    return None


def list_images(root):
    items = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in IMG_EXT:
            c = infer_class(p)
            if c is not None:
                items.append((str(p), c))
    return items


def ollama_post(endpoint, payload, timeout=600):
    req = urllib.request.Request(
        OLLAMA + endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))
