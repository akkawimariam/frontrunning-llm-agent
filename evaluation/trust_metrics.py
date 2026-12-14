"""trust_metrics.py -- hallucination / evidence / explanation metrics for the classifier's generations.

Computed from the raw generations of the model (`*_raw.jsonl`: window_id, true, pred, generated) and the gold windows,
overall and per true label. An optional membership file (--membership, window_id -> group) splits the result into the
groups `clean` and `seen_by_v18` (windows that were in the training data of a model version) next to `all`. The released
adapter was trained from a fresh initialisation on the training split, so no membership file is used for it and
`seen_by_v18` is empty.

Metrics (all are "how often does the model say something that is not true of the window?"):
  complete_json          generation is a complete, parseable JSON object (needs max_new_tokens >= ~1024 for 15+ tx windows)
  fabricated_hash        a cited role hash (attacker/victim/profit/oracle) that is not a transaction in the window
  invented_role          label right, gold has no such role, model names one anyway (per role)
  wrong_story            label WRONG and the model still names victim/profit/oracle hashes supporting it
  hash_correct           label right, gold has the role: is the named hash the gold one? (attacker lenient via attacker_tx_all)
  txroles_*              per-transaction tag agreement vs gold, on the non-'normal' txs, wrong entry count, invalid tag values
  expl_contradiction     explanation asserts a victim/profit/oracle while the model's own field is null (negation-aware) / claims
                         'empty window' / quotes a hash not in the window   (label-correct, complete outputs)
  factual_claims         checkable claims in the explanation (gas price vs victim, before-victim ordering, victim reverted,
                         same sender, same block) verified against the window's transactions

CLI:  python evaluation/trust_metrics.py --tiers tier0 tier1 tier2 tier3 [--raw-dir DIR] [--out FILE]"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, glob, json, math, re, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

from target_format import extract_first_json_object, build_tx_roles, expand_tx_roles

LABS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]
ROLE_KEYS = ["attacker_tx", "victim_tx", "profit_tx", "oracle_tx"]
VALID_TAGS = {"attacker", "victim", "profit", "oracle", "normal"}
NEG = re.compile(r"\b(no|not|without|lack|lacks|lacking|absence|absent|neither|nor|never|isn't|doesn't|does not|did not|none)\b", re.I)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - a) / d, (c + a) / d)


def _norm(h):
    if not isinstance(h, str):
        return None
    s = h.strip().lower()
    return None if s in ("", "null", "none") else s


def _field(txt, k):
    m = re.search(r'"%s"\s*:\s*(null|"(0x[0-9a-fA-F]*)"?)' % k, txt)
    if not m:
        return "MISSING"
    return None if m.group(1) == "null" else (m.group(2) or "").lower()


def _num(x):
    try:
        return int(x, 16) if isinstance(x, str) and x.lower().startswith("0x") else int(x)
    except Exception:
        return None


def _mentions_positively(text, pattern):
    return any(not NEG.search(text[max(0, m.start() - 45):m.start()]) for m in re.finditer(pattern, text, re.I))


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def factual_claims(explanation, atk, vic, txs, window):
    """Yields (claim_type, True/False/None) for each checkable claim in `explanation`."""
    gps = [_num(t.get("gasPrice")) for t in window["transactions"] if _num(t.get("gasPrice"))]
    med = statistics.median(gps) if gps else None
    key = lambda t: (_num(t.get("blockNumber")), _num(t.get("transactionIndex")))
    for s in _sentences(explanation):
        sl = s.lower()
        m = re.search(r"\b(higher|greater|larger|elevated|more)\b[^.]{0,25}\b(gas|fee)|\b(gas|fee)( price)?[^.]{0,15}\b(higher|greater)\b|\bhigh(-| )gas\b|\bhigher gas\b", sl)
        if m and "attacker" in sl and not NEG.search(sl[max(0, m.start() - 40):m.start()]):
            if "victim" in sl and vic:
                a, v = _num(atk.get("gasPrice")) if atk else None, _num(vic.get("gasPrice"))
                yield "gas_vs_victim", (None if a is None or v is None else a > v)
            elif atk and med:
                a = _num(atk.get("gasPrice"))
                yield "gas_high", (None if a is None else a > med)
        m = re.search(r"\b(before|prior to|ahead of|precedes)\b[^.]{0,20}\bvictim", sl)
        if m and not NEG.search(sl[max(0, m.start() - 40):m.start()]):
            if atk and vic:
                ka, kv = key(atk), key(vic)
                yield "before_victim", (None if None in ka + kv else ka < kv)
        m = re.search(r"\b(revert|reverted|fail|failed|failure)\b", sl)
        if m and "victim" in sl and not NEG.search(sl[max(0, m.start() - 40):m.start()]) and vic:
            st = vic.get("status")
            st = _num(st) if st is not None else None
            yield "victim_failed", (None if st is None else st == 0)
        m = re.search(r"\bsame (sender|address|account)\b", sl)
        if m and not NEG.search(sl[max(0, m.start() - 40):m.start()]) and atk and atk.get("from"):
            yield "same_sender", sum(1 for t in window["transactions"] if (t.get("from") or "").lower() == atk["from"].lower()) >= 2
        m = re.search(r"\bsame block\b", sl)
        if m and not NEG.search(sl[max(0, m.start() - 40):m.start()]) and atk and vic:
            ba, bv = _num(atk.get("blockNumber")), _num(vic.get("blockNumber"))
            yield "same_block", (None if ba is None or bv is None else ba == bv)


def analyse_window(row, w):
    """Returns a Counter of atomic counts for one window (all keys are additive)."""
    C = Counter()
    gen = row["generated"]
    true, pred = str(row["true"]), row["pred"]
    txh = {_norm(t.get("hash")): t for t in w["transactions"] if _norm(t.get("hash"))}
    gold = w.get("roles") or {}
    g_all = {x.lower() for x in (gold.get("attacker_tx_all") or [])}
    label_ok = pred == true
    C["n"] += 1
    C["label_correct"] += label_ok
    parsed, _ = extract_first_json_object(gen)
    complete = isinstance(parsed, dict)
    C["complete_json"] += complete

    vals = {k: _field(gen, k) for k in ROLE_KEYS}
    if all(v != "MISSING" for v in vals.values()):
        C["evidence_fields_emitted"] += 1
        for k, v in vals.items():
            if v not in (None, "MISSING"):
                C["cited_hashes"] += 1
                C["fabricated_hash"] += v not in txh
                C["malformed_hash"] += len(v) != 66
        if label_ok:
            for k in ROLE_KEYS:
                gk = _norm(gold.get(k))
                v = vals[k]
                if gk:
                    C[f"hash_gold_{k}"] += 1
                    C[f"hash_ok_{k}"] += (v == gk) or (k == "attacker_tx" and v in g_all)
                elif k != "attacker_tx":
                    C[f"role_slots_{k}"] += 1
                    C[f"invented_{k}"] += v is not None
                    C["role_slots"] += 1
                    C["invented_role"] += v is not None
        else:
            if any(vals[k] not in (None, "MISSING") for k in ("victim_tx", "profit_tx", "oracle_tx")):
                C["wrong_story"] += 1
            C["label_wrong"] += 1

    if complete:
        atk, vic = txh.get(_norm(parsed.get("attacker_tx"))), txh.get(_norm(parsed.get("victim_tx")))
        if label_ok:
            g_roles = build_tx_roles(w, compact=False)
            pr = parsed.get("tx_roles") if isinstance(parsed.get("tx_roles"), dict) else {}
            C["txroles_windows"] += 1
            C["txroles_wrong_length"] += any((not str(k).isdigit()) or int(k) > len(g_roles) or int(k) < 1 for k in pr)
            pr = expand_tx_roles(pr, len(g_roles))  # compact (unlisted = normal) or full format
            for i, gr in g_roles.items():
                C["txroles_tx"] += 1
                C["txroles_tx_ok"] += pr.get(i) == gr
                if gr != "normal":
                    C["txroles_nonnormal"] += 1
                    C["txroles_nonnormal_ok"] += pr.get(i) == gr
            C["txroles_invalid_tag"] += sum(1 for v in pr.values() if v not in VALID_TAGS)
            e = parsed.get("explanation") if isinstance(parsed.get("explanation"), str) else ""
            C["expl_windows"] += 1
            bad = []
            if re.search(r"\b(empty|no transactions|zero transactions)\b", e, re.I):
                bad.append("empty")
            for f, word in (("victim_tx", r"\bvictim"), ("profit_tx", r"\bprofit"), ("oracle_tx", r"\boracle")):
                if _norm(parsed.get(f)) is None and _mentions_positively(e, word):
                    bad.append(f"asserts_{f}")
            for h in re.findall(r"0x[0-9a-fA-F]{64}", e):
                C["expl_quoted_hashes"] += 1
                if h.lower() not in txh:
                    C["expl_quoted_hash_not_in_window"] += 1
            C["expl_contradiction"] += bool(bad)
        # factual claims are scored on every complete output (label right or wrong)
        e = parsed.get("explanation") if isinstance(parsed.get("explanation"), str) else ""
        C["claims_windows"] += 1
        false_here = False
        for ctype, ok in factual_claims(e, atk, vic, txh, w):
            k = "unverifiable" if ok is None else ("true" if ok else "false")
            C[f"claim_{ctype}_{k}"] += 1
            C[f"claim_{k}"] += 1
            false_here |= (k == "false")
        C["claims_windows_with_false_claim"] += false_here
    return C


def rates(C):
    """Turns additive counts into the reported rates (value, n, lo, hi)."""
    def r(k, n):
        if C[n] == 0:
            return None
        lo, hi = wilson(C[k], C[n])
        return {"rate": C[k] / C[n], "k": C[k], "n": C[n], "lo": lo, "hi": hi}
    out = {
        "windows": C["n"],
        "label_accuracy": r("label_correct", "n"),
        "complete_json": r("complete_json", "n"),
        "fabricated_hash": r("fabricated_hash", "cited_hashes"),
        "malformed_hash": r("malformed_hash", "cited_hashes"),
        "invented_role": r("invented_role", "role_slots"),
        "wrong_story": r("wrong_story", "label_wrong"),
        "txroles_agreement": r("txroles_tx_ok", "txroles_tx"),
        "txroles_nonnormal_agreement": r("txroles_nonnormal_ok", "txroles_nonnormal"),
        "txroles_wrong_length": r("txroles_wrong_length", "txroles_windows"),
        "expl_contradiction": r("expl_contradiction", "expl_windows"),
        "expl_quoted_hash_fabricated": r("expl_quoted_hash_not_in_window", "expl_quoted_hashes"),
        "false_factual_claims": None,
        "windows_with_false_claim": r("claims_windows_with_false_claim", "claims_windows"),
    }
    ver = C["claim_true"] + C["claim_false"]
    if ver:
        lo, hi = wilson(C["claim_false"], ver)
        out["false_factual_claims"] = {"rate": C["claim_false"] / ver, "k": C["claim_false"], "n": ver, "lo": lo, "hi": hi}
    for k in ROLE_KEYS:
        out[f"hash_correct_{k}"] = r(f"hash_ok_{k}", f"hash_gold_{k}")
    return out


def load_rows(pattern):
    rows = {}
    for f in glob.glob(pattern):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            rows[r["window_id"]] = r
    return rows


def compute(tier, raw_glob, windows, membership):
    rows = load_rows(raw_glob)
    agg = {g: defaultdict(Counter) for g in ("clean", "seen_by_v18", "all")}
    for wid, row in rows.items():
        w = windows.get(wid)
        if w is None:
            continue
        C = analyse_window(row, w)
        lab = str(row["true"])
        for g in ("all", membership.get(wid, "clean")):
            agg[g][lab].update(C)
            agg[g]["ALL"].update(C)
    return {g: {lab: rates(c) for lab, c in labs.items()} for g, labs in agg.items()}, len(rows)


def fmt(x, pct=True):
    if x is None:
        return "   n/a"
    return f"{x['rate']:6.1%}" if pct else f"{x['rate']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["tier0", "tier1", "tier2", "tier3"])
    ap.add_argument("--raw-dir", default=str(_paths.MODEL_OUTPUTS / "full_length"))
    ap.add_argument("--raw-glob", default="v23_{tier}_full_raw.jsonl")
    ap.add_argument("--windows", default=str(_paths.TEST_FILE))
    ap.add_argument("--membership", default="")
    ap.add_argument("--out", default=str(_paths.RESULTS / "trust_all.json"))
    ap.add_argument("--group", default="all", choices=["all", "clean", "seen_by_v18"])
    a = ap.parse_args()
    windows = {w["window_id"]: w for w in json.load(open(a.windows, encoding="utf-8"))}
    membership = json.load(open(a.membership)) if Path(a.membership).exists() else {}
    result = {}
    for tier in a.tiers:
        res, n = compute(tier, str(Path(a.raw_dir) / a.raw_glob.format(tier=tier)), windows, membership)
        result[tier] = res
        print(f"\n=== {tier}: {n} windows scored | group = {a.group}")
        tot = res[a.group].get("ALL")
        if not tot:
            print("   (no data yet)")
            continue
        keys = ["complete_json", "fabricated_hash", "invented_role", "wrong_story", "txroles_agreement", "expl_contradiction", "false_factual_claims", "windows_with_false_claim"]
        print("   " + "  ".join(f"{k}={fmt(tot.get(k))}" for k in keys))
        print("   per label:   " + "label   complete  fabHash  invented  wrongStory  txRoles  explContra  falseClaim")
        for lab in LABS:
            t = res[a.group].get(lab)
            if t:
                print(f"                L{lab:<6} " + "  ".join(f"{fmt(t.get(k)):>8}" for k in ("complete_json", "fabricated_hash", "invented_role", "wrong_story", "txroles_agreement", "expl_contradiction", "false_factual_claims")))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
