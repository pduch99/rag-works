# agentic rag: instead of one search, the model decides what to do next. it starts with the normal search, reads short
# notes on what came back, then picks a tool: search again with its own query, ask for the direction between two map
# places, or stop and answer. at most MAX_STEPS decisions, every step goes in the trace
import os
import re

from .config import PROVIDERS

MAX_STEPS = int(os.getenv("AGENT_STEPS", 3))

PLAN = """You are gathering evidence to answer a question about a document collection (text pages and a campus map).
Question: {question}

Notes so far:
{notes}

Tools:
- {{"tool": "search", "query": "..."}}  search the documents again with a different query (other words, one part of the question)
- {{"tool": "spatial", "a": "place", "b": "place"}}  direction between two labeled places on the map
- {{"tool": "answer"}}  the notes are enough to answer

You have {left} tool call(s) left. Pick the one most useful next step. Reply with one JSON object only."""


def note(h):
    where = h.get("label") or ("table" if h.get("sub") == "table" else "text")
    text = re.sub(r"\s+", " ", h["text"])[:160]
    return f"{h['doc']} p{h['page']} {where}: {text}"


def gather(kb, key, question, provider, q, tm, search_fn):
    """returns (hits, steps, facts, calls). hits = everything found, first search first, no duplicates"""
    from .check import parse_json
    from .llm import chat
    from .spatial import facts as spatial_facts
    hits, seen, steps, facts, calls = [], set(), [], [], 0

    def add(new):
        fresh = [h for h in new if h["id"] not in seen]
        for h in fresh:
            seen.add(h["id"])
            hits.append(h)
        return fresh
    first = add(search_fn(question))
    steps.append({"tool": "search", "args": question, "found": len(first)})
    notes = [f"search \"{question}\" found:"] + [f"  - {note(h)}" for h in first[:5]]
    for left in range(MAX_STEPS, 0, -1):
        raw, secs = chat(provider, PROVIDERS[provider]["text"], [PLAN.format(question=question, notes="\n".join(notes), left=left)], max_tokens=300)
        tm.model("agent plan", secs)
        calls += 1
        j = parse_json(raw) or {"tool": "answer"}
        tool = str(j.get("tool", "answer")).lower()
        if tool == "search" and str(j.get("query", "")).strip():
            qq = str(j["query"])[:200]
            fresh = add(search_fn(qq))
            steps.append({"tool": "search", "args": qq, "found": len(fresh)})
            notes += [f"search \"{qq}\" found {len(fresh)} new:"] + [f"  - {note(h)}" for h in fresh[:4]]
        elif tool == "spatial" and j.get("a") and j.get("b"):
            a, b = str(j["a"])[:60], str(j["b"])[:60]
            with tm.stage("spatial facts"):
                f = spatial_facts(kb, f"{a} relative to {b}", hits)
            steps.append({"tool": "spatial", "args": f"{a} / {b}", "found": int(bool(f))})
            if f:
                facts.append(f)
            notes.append(f"spatial {a} / {b}: " + (f.split("\n", 2)[1] if f else "no labeled places matched"))
        else:
            steps.append({"tool": "answer", "args": "", "found": 0})
            break
    return hits, steps, "\n".join(facts), calls
