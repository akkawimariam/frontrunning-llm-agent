"""
learned_rag.py (2026-10-01) -- the feedback loop's knowledge, delivered THROUGH the RAG context block.

raft_prompt.build_context_from_candidates() calls learned_sections(); its output is spliced into the same
"--- RETRIEVED CONTEXT ---" block as the definitions / disambiguation rules, so training, live and eval all get
it from the one RAG builder. Active only when env CLEAN_LOOP_RULES is set (otherwise returns [] -> no change).

  CLEAN_LOOP_RULES    json list of {"id","cycle","kind":"hard"|"routed","labels":[..],"text"}
        kind "hard"   -> always shown (even when the router finds no candidate label)
        kind "routed" -> shown only when the window's routed candidate labels overlap "labels"
  CLEAN_LOOP_EXAMPLES json list of verified false alarms {"family","label","window_summary","wrong_output_summary",
        "reason","digest"}: up to MAX_EXAMPLES whose claimed label is among the routed candidates (same family first),
        never the window itself (digest match) -- so a training window cannot see its own answer.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import hashlib, json, os

MAX_EXAMPLES = 2
_CACHE = {}


def _load(path):
    if not path:
        return None
    try:
        m = os.path.getmtime(path)
    except OSError:
        return []
    c = _CACHE.get(path)
    if c and c[0] == m:
        return c[1]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    _CACHE[path] = (m, data)
    return data


def exclude_labels():
    """Labels whose referee verdict depends on information the model cannot see in its prompt (e.g. label 7: liquidation
    EVENT logs / opaque selectors) -- their 'mistakes' must not be taught or shown. File: <dir of CLEAN_LOOP_RULES>/exclude_labels.txt"""
    p = os.environ.get("CLEAN_LOOP_RULES")
    if not p:
        return set()
    f = os.path.join(os.path.dirname(p), "exclude_labels.txt")
    try:
        return {x.strip() for x in open(f).read().replace(",", " ").split() if x.strip()}
    except OSError:
        return set()


def exclude_digests():
    """Window digests whose mistakes must not be taught/shown (e.g. L7 false alarms that DO carry the visible liquidation
    signature, so the model has nothing observable to learn from). File: <dir of CLEAN_LOOP_RULES>/exclude_digests.json"""
    p = os.environ.get("CLEAN_LOOP_RULES")
    if not p:
        return set()
    try:
        return set(json.load(open(os.path.join(os.path.dirname(p), "exclude_digests.json"))))
    except (OSError, ValueError):
        return set()


def window_digest(window):
    hs = [str(t.get("hash", "")).lower() for t in (window or {}).get("transactions", []) if isinstance(t, dict)]
    return hashlib.sha1("|".join(hs).encode()).hexdigest()


def learned_sections(candidates, window=None):
    rules = _load(os.environ.get("CLEAN_LOOP_RULES"))
    if rules is None:               # clean-loop mode off
        return []
    cands = {str(c) for c in (candidates or [])}
    out = []
    hard = [r["text"] for r in rules if r.get("kind", "hard") == "hard"]
    routed = [r["text"] for r in rules if r.get("kind") == "routed" and cands & {str(x) for x in r.get("labels", [])}]
    if hard:
        out.append("Learned hard rules (always apply):")
        out.extend(f"- {t}" for t in hard)
    if routed:
        out.append("Learned disambiguation rules (added from verified live mistakes; apply BEFORE deciding the label):")
        out.extend(f"- {t}" for t in routed)
    # 2026-10-05 (loop_v3 evidence test): optional receipt-log evidence line for this window, precomputed by the agent's
    # log tool. env CLEAN_LOOP_EVIDENCE = json {window_digest: text}; unset -> nothing changes.
    ev = _load(os.environ.get("CLEAN_LOOP_EVIDENCE")) or {}
    if ev and window is not None:
        txt = ev.get(window_digest(window))
        if txt:
            out.append("Transaction-log evidence for this window (from the transaction receipts):")
            out.append(f"- {txt}")
    ex = _load(os.environ.get("CLEAN_LOOP_EXAMPLES")) or []
    excl = exclude_labels()
    ex = [e for e in ex if str(e.get("label")) not in excl]
    _xd = exclude_digests()
    if _xd:
        ex = [e for e in ex if e.get("digest") not in _xd]
    if ex and cands:
        me = window_digest(window) if window is not None else None
        fam = ((window or {}).get("_live_construction") or {}).get("family")
        pool = [e for e in ex if str(e.get("label")) in cands and e.get("digest") != me]
        pool.sort(key=lambda e: (e.get("family") != fam,))        # same family first, then file order
        if pool:
            out.append("Confirmed false alarms from earlier live runs (verified wrong; the correct answer for each was benign):")
            for e in pool[:MAX_EXAMPLES]:
                out.append(f"- A past window ({e.get('family')}):\n{e.get('window_summary')}\n"
                           f"  The answer given was {e.get('wrong_output_summary')}\n"
                           f"  Verified correct answer: benign.")
    return out
