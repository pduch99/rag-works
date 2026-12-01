# graphrag, local search. build: a model pulls entities + relations out of every text chunk, and map labels become
# nodes with direction edges to their nearest neighbours (code, no model). query: find the entities the question names,
# walk one hop out, rank chunks by how many of those entities they're tied to, and hand the relations over as facts
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from . import kb as kbs
from . import layout as lay
from .config import PROVIDERS
from .index import all_chunks, box_of, status
from .spatial import STOP, dist, direction

EXTRACT = """Extract the entities and the relations between them from this text, for a knowledge graph.
Entities: places, buildings, offices, programs, dates, deadlines, events, terms, people's roles.
Relations: short verb phrases, e.g. "begins on", "located in", "connects to", "deadline is".
Use names exactly as written in the text. At most 15 relations.
Reply with JSON only: {{"entities": [["name", "type"]], "relations": [["source", "relation", "target"]]}}

<text>
{text}
</text>"""

_lock = threading.Lock()         # guards the extraction cache (worker threads write to it)
_build_lock = threading.Lock()   # one graph build at a time. separate from _lock or the build deadlocks on its own workers
_graphs = {}


def norm(name):
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))


def words(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 1]


def graph_file(kb, key):
    return kbs.data_dir(kb) / f"graph_{key}.json"


def extract_cache(kb):
    return kbs.kb_dir(kb) / "cache" / "graph.json"


def extract(text, provider, cache):
    """entities + relations for one chunk, cached by its text so a rebuild costs nothing"""
    from .check import parse_json
    from .llm import chat
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    if h in cache:
        return cache[h]
    raw, _ = chat(provider, PROVIDERS[provider]["text"], [EXTRACT.format(text=text[:1500])], max_tokens=900)
    j = parse_json(raw) or {}
    ents = [[str(e[0]), str(e[1]) if len(e) > 1 else ""] for e in j.get("entities", []) if isinstance(e, list) and e]
    rels = [[str(r[0]), str(r[1]), str(r[2])] for r in j.get("relations", []) if isinstance(r, list) and len(r) >= 3]
    out = {"entities": ents[:30], "relations": rels[:15]}
    with _lock:
        cache[h] = out
    return out


def build(kb, key, provider, log=print):
    """one model call per text chunk (cached), map labels from the pdf for free. writes data/<kb>/graph_<key>.json"""
    chunks = all_chunks(kb, key)
    cf = extract_cache(kb)
    cache = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
    nodes, edges = {}, []

    def node(name, typ, cid):
        k = norm(name)
        if len(k) < 2:
            return None
        n = nodes.setdefault(k, {"name": name, "type": typ, "chunks": []})
        if cid and cid not in n["chunks"]:
            n["chunks"].append(cid)
        return k
    texts = [c for c in chunks if c["meta"]["kind"] != "visual"]
    log(f"graph: extracting entities from {len(texts)} text chunks ({sum(hashlib.sha1(c['text'].encode('utf-8')).hexdigest()[:16] in cache for c in texts)} cached)")
    with ThreadPoolExecutor(int(__import__("os").getenv("LLM_WORKERS", 3))) as pool:
        found = list(pool.map(lambda c: extract(c["text"], provider, cache), texts))
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    for c, f in zip(texts, found):
        for name, typ in f["entities"]:
            node(name, typ, c["id"])
        for s, r, t in f["relations"]:
            a, b = node(s, "", c["id"]), node(t, "", c["id"])
            if a and b and a != b:
                edges.append([a, r, b, c["id"]])
    # map labels: a node per label, tied to the crops that contain it, with direction edges to the 3 nearest labels
    vis = [c for c in chunks if c["meta"]["kind"] == "visual"]
    for doc, page in sorted({(c["meta"]["doc"], c["meta"]["page"]) for c in vis}):
        path = kbs.kb_dir(kb) / "docs" / doc
        if not path.exists() or kbs.kind(path) != "pdf":
            continue
        labs = [l for l in lay.analyze(path, page)["labels"] if len(words(l["text"])) and not re.match(r"revision|date", l["text"], re.I)]
        crops = [(c["id"], box_of(c["meta"])) for c in vis if c["meta"]["doc"] == doc and c["meta"]["page"] == page]
        for l in labs:
            k = node(l["text"], "map label", None)
            for cid, b in crops:
                if b and b[0] <= l["x"] <= b[2] and b[1] <= l["y"] <= b[3] and cid not in nodes[k]["chunks"]:
                    nodes[k]["chunks"].append(cid)
            for o in sorted((o for o in labs if o["text"] != l["text"]), key=lambda o: dist(o, l))[:3]:
                edges.append([k, f"is {direction(l, o)}", norm(o["text"]), ""])
    out = {"built": (status(kb, key) or {}).get("built"), "nodes": nodes, "edges": edges}
    graph_file(kb, key).write_text(json.dumps(out), encoding="utf-8")
    _graphs.pop((kb, key), None)
    log(f"graph: {len(nodes)} entities, {len(edges)} relations")
    return out


def load(kb, key, provider=None, log=print):
    """the graph for an index, built on first use and rebuilt when the index is rebuilt"""
    tag = (status(kb, key) or {}).get("built")
    hit = _graphs.get((kb, key))
    if hit and hit["built"] == tag:
        return hit
    f = graph_file(kb, key)
    g = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if not g or g.get("built") != tag:
        if not provider:
            raise RuntimeError(f"no graph for {key} yet. python cli.py graph {kb} ... builds it")
        with _build_lock:
            g = build(kb, key, provider, log)
    _graphs[(kb, key)] = g
    return g


def seeds(g, question):
    """entities the question names: most of the entity's words appear in the question, or its exact name does"""
    q, ql = set(words(question)), " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    out = []
    for k, n in g["nodes"].items():
        w = words(n["name"])
        if not w:
            continue
        hit = sum(x in q for x in w)
        if (len(k) >= 5 and f" {k} " in f" {ql} ") or (hit >= 2 and hit / len(w) >= .5) or (len(w) == 1 and hit and len(w[0]) >= 5):
            out.append(k)
    return out


def search(kb, key, question, n, provider=None):
    """graph-ranked chunks: seed entities count 1, their one-hop neighbours count 0.5"""
    from .retrieve import hit
    g = load(kb, key, provider)
    s = seeds(g, question)
    weight = {k: 1.0 for k in s}
    for a, _, b, _c in g["edges"]:
        if a in weight and b not in weight:
            weight[b] = max(weight.get(b, 0), .5)
        if b in s and a not in weight:
            weight[a] = max(weight.get(a, 0), .5)
    score = {}
    for k, w in weight.items():
        for cid in g["nodes"].get(k, {}).get("chunks", []):
            score[cid] = score.get(cid, 0) + w
    for a, _, b, cid in g["edges"]:   # a relation that links two seeds is strong evidence for its chunk
        if cid and a in s and b in s:
            score[cid] = score.get(cid, 0) + 1
    by_id = {c["id"]: c for c in all_chunks(kb, key)}
    top = sorted((c for c in score if c in by_id), key=lambda c: -score[c])[:n]
    best = max([score[c] for c in top] or [1])
    return [hit(by_id[c], graph=round(score[c], 2), graph_score=round(score[c] / best, 4)) for c in top]


def facts(kb, key, question, limit=12):
    """the relations around the entities the question names, as plain lines for the prompt"""
    g = load(kb, key)
    s = set(seeds(g, question))
    if not s:
        return ""
    name = lambda k: g["nodes"].get(k, {}).get("name", k)
    lines, seen = [], set()
    for a, r, b, _ in sorted(g["edges"], key=lambda e: -((e[0] in s) + (e[2] in s))):
        if (a in s or b in s) and (a, r, b) not in seen:
            seen.add((a, r, b))
            lines.append(f"- {name(a)[:50]} {r} {name(b)[:50]}")
            if len(lines) == limit:
                break
    return "Graph facts (relations pulled from the documents when the index was built):\n" + "\n".join(lines) if lines else ""
