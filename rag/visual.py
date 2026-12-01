# visual document retrieval, colpali style: the image crops themselves get embedded (many vectors per image, one per
# patch) and a question is matched against them with late interaction (maxsim). no text description in between.
# needs the optional extras:  pip install -r requirements-visual.txt   (torch + colpali-engine)
import os
import threading

from . import kb as kbs
from .config import ROOT
from .index import all_chunks, status

VISUAL_MODEL = os.getenv("VISUAL_MODEL", "vidore/colSmol-256M")   # small, runs on cpu. vidore/colqwen2.5-v0.2 is stronger, needs ~6 gb gpu
_m, _idx = {}, {}
_lock = threading.Lock()


def model():
    """loads the retriever model once. clear error if the extras aren't installed"""
    with _lock:
        if "m" in _m:
            return _m["m"], _m["p"], _m["dev"]
        try:
            import torch
            from colpali_engine import models as cm
        except ImportError as e:
            raise RuntimeError("visual retrieval needs the extras: pip install -r requirements-visual.txt") from e
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        name = VISUAL_MODEL.lower()
        if "qwen2.5" in name or "qwen2_5" in name:
            M, P = cm.ColQwen2_5, cm.ColQwen2_5_Processor
        elif "qwen2" in name:
            M, P = cm.ColQwen2, cm.ColQwen2Processor
        elif "pali" in name:
            M, P = cm.ColPali, cm.ColPaliProcessor
        else:
            M, P = cm.ColIdefics3, cm.ColIdefics3Processor
        try:
            m = M.from_pretrained(VISUAL_MODEL, dtype=dtype)   # transformers 5 name
        except TypeError:
            m = M.from_pretrained(VISUAL_MODEL, torch_dtype=dtype)   # older transformers
        m = m.to(dev).eval()
        _m.update(m=m, p=P.from_pretrained(VISUAL_MODEL), dev=dev)
        return _m["m"], _m["p"], _m["dev"]


def index_file(kb, key):
    return kbs.data_dir(kb) / f"visual_{key}.pt"


def build(kb, key, log=print, batch=4):
    """embeds every image crop of an index once. saved next to the index, rebuilt when the index is rebuilt"""
    import torch
    from PIL import Image
    m, p, dev = model()
    vis = [c for c in all_chunks(kb, key) if c["meta"]["kind"] == "visual" and c["meta"].get("crop")]
    log(f"visual: embedding {len(vis)} image crops with {VISUAL_MODEL} on {dev}")
    embs = []
    for i in range(0, len(vis), batch):
        imgs = [Image.open(ROOT / c["meta"]["crop"]).convert("RGB") for c in vis[i:i + batch]]
        for im in imgs:
            im.thumbnail((1024, 1024))
        with torch.no_grad():
            out = m(**p.process_images(imgs).to(dev))
        embs += [e.to("cpu", torch.float32) for e in out]
    d = {"built": (status(kb, key) or {}).get("built"), "model": VISUAL_MODEL, "ids": [c["id"] for c in vis], "embs": embs}
    torch.save(d, index_file(kb, key))
    _idx.pop((kb, key), None)
    return d


def load(kb, key, log=print):
    import torch
    tag = (status(kb, key) or {}).get("built")
    hit = _idx.get((kb, key))
    if hit and hit["built"] == tag and hit["model"] == VISUAL_MODEL:
        return hit
    f = index_file(kb, key)
    d = torch.load(f, weights_only=False) if f.exists() else None
    if not d or d.get("built") != tag or d.get("model") != VISUAL_MODEL:
        d = build(kb, key, log)
    _idx[(kb, key)] = d
    return d


def search(kb, key, question, n):
    """image crops ranked by late-interaction score against the question"""
    import torch
    from .retrieve import hit
    d = load(kb, key)
    if not d["ids"]:
        return []
    m, p, dev = model()
    with torch.no_grad():
        q = m(**p.process_queries([question]).to(dev)).to("cpu", torch.float32)
    scores = p.score_multi_vector([q[0]], d["embs"])[0].tolist()
    by_id = {c["id"]: c for c in all_chunks(kb, key)}
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
    best = max(scores[order[0]], 1e-9)
    return [hit(by_id[d["ids"][i]], vis=round(scores[i], 3), vis_score=round(scores[i] / best, 4)) for i in order if d["ids"][i] in by_id]
