"""RAFT prompt assembly. Injects a RETRIEVED CONTEXT block between the system
instructions and the window, at one of 4 tier levels (content ablation):

  tier 0  bare                         -- no retrieved context
  tier 1  + heuristic checklist(s)     -- for the label(s) the k neighbours carry
  tier 2  + 9-label definition glossary
  tier 3  + k neighbour worked-examples

Uniform structure for every label: retrieval decides WHICH heuristic(s) get
injected (that is what makes it retrieval-augmented). For labels where
retrieval precision is low the injected heuristic is often the wrong one --
and the tier ablation is meant to reveal exactly that.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import hashlib
import json
from prompt_format import format_prompt
from kb_loader import HEURISTICS_V18, WEIGHTS_V18, MI_V18, disambiguation_for
import router as content_router

WORKED_EXAMPLES_K = 3  # total examples per window at tier3, split across candidates

# ---- v17's original thin checklists, kept only as a fallback reference --
# (superseded by HEURISTICS_V18 below, which build_context() actually uses). ----
HEURISTICS = {
    "0": ("Displacement (L0): attacker tx is BEFORE the victim, same or <=2 blocks; "
          "attacker gasPrice >= victim's and usually within 1-3x (often near-identical "
          "-- a gas clone); the victim tx REVERTS ~80% of the time; attacker and victim "
          "call DIFFERENT contracts and share no token/pool. No third profit tx."),
    "1": ("Insertion / sandwich (L1): three legs -- attacker buy, victim trade, attacker "
          "sell -- all same block, attacker legs bracket the victim; attacker profit tx "
          "moves the token back out. Attacker gas >= victim gas."),
    "2": ("Suppression (L2): attacker floods the block with high-gas txs (often same "
          "sender, sequential nonces, same target) to delay/stuff out a competitor; "
          "the suppressed tx often reverts or is pushed to a later block. No victim role."),
    "3": ("NFT mint sniping (L3): priority gas auction on a mint fn. Attacker = the "
          "highest-gasPrice SUCCESSFUL mint next to a FAILED (reverted) victim mint; "
          "~98% byte-identical calldata (same selector, same args); attacker tx-index "
          "< victim tx-index in the same block."),
    "4": ("NFT buy displacement (L4): attacker buys the exact listed NFT (same "
          "marketplace contract, same tokenId) just before the victim's buy of the "
          "same item; victim buy reverts or gets a worse item. Attacker gas > victim."),
    "5": ("Auction reactive overbid (L5): attacker places a bid immediately after "
          "seeing the victim's bid on the same auction contract/item, outbidding by a "
          "small margin, same or next block."),
    "6": ("Oracle displacement (L6): a Chainlink price update (AnswerUpdated / OCR "
          "transmit) lands at or just before the attacker, within ~2 blocks; the "
          "attacker liquidates the now-underwater position (often via a proxy, so NO "
          "LiquidationCall event); attacker gasPrice >= oracle tx gasPrice. No victim role."),
    "7": ("Atomic sandwich (L7): a single attacker tx contains buy+victim-effect+sell "
          "internally (one hash, bundled); look for a large multi-hop swap that both "
          "moves and restores the pool within one transaction."),
    "benign": ("Benign: no consistent attacker/victim ordering, no gas-outbid pattern, "
               "no reverted competitor, transactions are unrelated ordinary activity."),
}

LABEL_GLOSSARY = (
    "Label definitions: 0=Displacement (2-leg front-run, no profit tx) | "
    "1=Insertion (3-leg sandwich with profit tx) | 2=Suppression (block stuffing) | "
    "3=NFT Mint Sniping | 4=NFT Buy Displacement | 5=Auction Reactive Overbid | "
    "6=Oracle Displacement (liquidation after oracle update) | "
    "7=Atomic Sandwich (single bundled tx) | benign=no attack."
)


def _hx(v):
    try:
        return int(v, 16) if isinstance(v, str) and str(v).startswith("0x") else int(v)
    except Exception:
        return 0


def render_neighbour(nb: dict, train_window: dict, idx: int) -> str:
    roles = train_window.get("roles") or {}
    rmap = {}
    for k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx"):
        h = (roles.get(k) or "")
        if h:
            rmap[h.lower()] = k.replace("_tx", "")
    lines = [f"[Example {idx} | label {nb['label']} | similarity {nb['sim']:.2f}]"]
    for i, t in enumerate((train_window.get("transactions") or [])[:5], 1):
        h = (t.get("hash") or "").lower()
        role = rmap.get(h, "normal")
        inp = t.get("input") or ""
        sel = inp[2:10] if isinstance(inp, str) and inp.startswith("0x") and len(inp) >= 10 else "-"
        lines.append(
            f"  tx{i}: role={role} to={(t.get('to') or '')[:10]} sel={sel} "
            f"gas={_hx(t.get('gasPrice'))//10**9}gwei status={t.get('status')}"
        )
    return "\n".join(lines)


def render_routed_example(w: dict, idx: int) -> str:
    """Same rendering as render_neighbour(), but the example window carries
    its own `roles` dict directly (it's a full window from the label store,
    not a separate neighbour-metadata + train_window pair) -- no similarity
    score either, since routed retrieval isn't a nearest-neighbour search."""
    roles = w.get("roles") or {}
    rmap = {}
    for k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx"):
        h = (roles.get(k) or "")
        if h:
            rmap[h.lower()] = k.replace("_tx", "")
    lines = [f"[Example {idx} | label {w.get('label')}]"]
    for i, t in enumerate((w.get("transactions") or [])[:5], 1):
        h = (t.get("hash") or "").lower()
        role = rmap.get(h, "normal")
        inp = t.get("input") or ""
        sel = inp[2:10] if isinstance(inp, str) and inp.startswith("0x") and len(inp) >= 10 else "-"
        lines.append(
            f"  tx{i}: role={role} to={(t.get('to') or '')[:10]} sel={sel} "
            f"gas={_hx(t.get('gasPrice'))//10**9}gwei status={t.get('status')}"
        )
    return "\n".join(lines)


def _stable_index_seed(window: dict, label: str) -> int:
    """Deterministic per-(window, label) seed -- NOT randomness at call time.
    Same window always picks the same examples (train/eval/live parity,
    reproducible eval runs), but different windows routed to the same
    label generally land on different examples instead of one fixed
    exemplar being shown everywhere."""
    basis = window.get("window_id") or ((window.get("transactions") or [{}])[0].get("hash") or "")
    h = hashlib.sha256(f"{basis}:{label}".encode()).hexdigest()
    return int(h[:8], 16)


def pick_worked_examples(candidates: list, store: dict, current_window: dict, k: int = WORKED_EXAMPLES_K) -> list:
    """Routed replacement for k-NN neighbour search: for each candidate label
    (0-2, ranked by content_router.route()), pull example windows from that
    label's pool in `store` (dict: label -> list of TRAIN windows), picked
    deterministically by _stable_index_seed. The first candidate gets the
    larger share of k when candidates don't divide evenly. Excludes the
    current window from its own examples (self-leakage guard -- only matters
    when rendering a TRAIN row during training, a harmless no-op otherwise)."""
    if not candidates or not store:
        return []
    cur_id = current_window.get("window_id")
    n_cand = len(candidates)
    base, rem = divmod(k, n_cand)
    shares = [base + (1 if i < rem else 0) for i in range(n_cand)]

    out = []
    for label, n in zip(candidates, shares):
        if n <= 0:
            continue
        pool = sorted(
            (w for w in store.get(label, []) if w.get("window_id") != cur_id),
            key=lambda w: w.get("window_id") or "",
        )
        if not pool:
            continue
        start = _stable_index_seed(current_window, label) % len(pool)
        out.extend(pool[(start + i) % len(pool)] for i in range(min(n, len(pool))))
    return out


def build_context(neighbours, train_windows_by_id, tier: int) -> str:
    if tier <= 0:
        return ""
    labels_seen = []
    for nb in neighbours:
        if nb["label"] not in labels_seen:
            labels_seen.append(nb["label"])
    labels_set = set(labels_seen)
    parts = ["--- RETRIEVED CONTEXT ---"]
    # tier 1: heuristic checklist(s) for the neighbour label(s) -- v18 content
    # (richer per-label definitions + hard gates, replacing v17's one-paragraph
    # HEURISTICS dict; see raft_kb_v18.py).
    hchunks = [HEURISTICS_V18[l] for l in labels_seen if l in HEURISTICS_V18]
    if hchunks:
        parts.append("Relevant attack heuristics (from structurally similar past cases):")
        parts.extend(f"- {c}" for c in hchunks)
    # explicit tie-break rules for confusable label pairs seen among neighbours
    # -- this is what v17 was missing: the checklist above states each label's
    # OWN signature but never tells the model which one wins when a window is
    # plausible under two labels at once.
    dis = disambiguation_for(labels_set)
    if dis:
        parts.append("Disambiguation rules (apply BEFORE deciding the label):")
        parts.extend(f"- {r}" for r in dis)
    # tier 2: + glossary
    if tier >= 2:
        parts.append(LABEL_GLOSSARY)
    # tier 3: + worked examples -- EXCEPT for the 0/1 (Displacement/Insertion)
    # confusable pair, where v17's tier-ablation measured worked examples
    # making things WORSE, not better (L0 F1 0.260->0.187, L1 0.687->0.660,
    # tier1->tier3): the retrieved neighbours for these windows are dominated
    # by the same tx-count/shape confound the model already over-indexes on,
    # so showing more of them reinforces the shortcut instead of correcting
    # it. The disambiguation rule above is the intended fix for this pair;
    # worked examples stay enabled for every other label-set, where tier3
    # measured a real gain (L3/L6/L7 all improved under tier3).
    if tier >= 3 and not (labels_set & {"0", "1"}):
        parts.append("Worked examples (nearest labelled windows):")
        for j, nb in enumerate(neighbours, 1):
            tw = train_windows_by_id.get(nb["window_id"])
            if tw:
                parts.append(render_neighbour(nb, tw, j))
    parts.append("--- END RETRIEVED CONTEXT ---")
    parts.append("Weigh this context as evidence; it may be imperfect. Decide from the "
                 "transactions themselves.")
    return "\n".join(parts)


def build_context_routed(window: dict, tier: int = 1, store: dict = None) -> str:
    """2026-09-21 replacement for build_context(): candidate labels come from
    content_router.route() (structural features on the transactions
    themselves), not a similarity search over training neighbours. This is
    what makes it single-pass: routing needs no prior model call and no
    embedding search, so it can run BEFORE the one generate() call, live and
    in training, identically.

    tier 1 (default, always attached): label definitions + heuristic
      checklist for the routed candidate label(s), plus any disambiguation
      rule whose label-set overlaps the candidates (this is where the new
      L2-vs-benign / L2-vs-0 rules fire automatically, every window, not
      only on escalation).
    tier 2: + Monte Carlo heuristic weights for the same candidates.
    tier 3: + MI/co-occurrence relationships for the same candidates, +
      worked examples picked by the SAME routed candidates when `store` is
      given (dict: label -> list of TRAIN windows) -- reinstated
      2026-09-22, see pick_worked_examples.

    Takes the full window (not just its transactions) because worked-example
    selection needs the window's own identity (window_id) for deterministic,
    reproducible picks -- see _stable_index_seed.

    Returns "" (no context block) when the router finds no structural
    signal -- the model decides from the transactions alone, same as bare,
    for windows with nothing distinctive to route on.
    """
    if tier <= 0:
        return ""
    candidates = content_router.route(window.get("transactions") or [])
    return build_context_from_candidates(candidates, tier, store=store, current_window=window)


def build_context_from_candidates(candidates: list, tier: int, store: dict = None,
                                   current_window: dict = None) -> str:
    """The candidate -> context-block rendering half of build_context_routed(),
    split out so eval's corrupted-context condition can render the SAME KB
    lookup / tier logic for a label list that did NOT come from route() --
    e.g. a confusable label swapped in for the causal-dependency check --
    without duplicating (and risking drifting from) this logic.

    store / current_window: optional, only used for tier3 worked examples
    (see pick_worked_examples). Omitting store keeps tier3 as heuristics +
    weights + MI only, no examples -- the pre-2026-09-22-reinstatement
    behaviour, still valid for callers that don't have a store handy."""
    # 2026-10-01 feedback loop: learned rules + verified false-alarm examples delivered through the RAG block
    # (no-op unless env CLEAN_LOOP_RULES is set; see learned_rag.py)
    try:
        import learned_rules as learned_rag
        _learned = learned_rag.learned_sections(candidates, current_window)
    except ImportError:
        _learned = []
    if tier <= 0 or (not candidates and not _learned):
        return ""
    parts = ["--- RETRIEVED CONTEXT ---"]
    hchunks = [HEURISTICS_V18[l] for l in candidates if l in HEURISTICS_V18]
    if hchunks:
        parts.append("Relevant attack definitions and heuristics (matched to this window's structure):")
        parts.extend(f"- {c}" for c in hchunks)
    dis = disambiguation_for(set(candidates))
    if dis:
        parts.append("Disambiguation rules (apply BEFORE deciding the label):")
        parts.extend(f"- {r}" for r in dis)
    parts.extend(_learned)
    if tier >= 2:
        wchunks = [WEIGHTS_V18[l] for l in candidates if l in WEIGHTS_V18]
        if wchunks:
            parts.append("Heuristic importance weights (Monte-Carlo-validated, per label):")
            parts.extend(f"- Label {l}:\n{WEIGHTS_V18[l]}" for l in candidates if l in WEIGHTS_V18)
    if tier >= 3:
        mchunks = [MI_V18[l] for l in candidates if l in MI_V18]
        if mchunks:
            parts.append("Mutual-information / co-occurrence findings (per label):")
            parts.extend(f"- Label {l}:\n{MI_V18[l]}" for l in candidates if l in MI_V18)
        # Worked examples -- reinstated 2026-09-22, now picked by ROUTING
        # (which label(s) content_router found) instead of embedding
        # similarity search: see pick_worked_examples. Suppressed for the
        # 0/1 confusable pair only, same as the old k-NN system measured
        # (worked examples made L0/L1 WORSE there: L0 F1 0.260->0.187,
        # tier1->tier3) -- the disambiguation rule above is the intended
        # fix for that pair; examples stay enabled for every other
        # label-set, where tier3 measured a real gain (L3/L6/L7).
        if store and current_window is not None and not (set(candidates) & {"0", "1"}):
            examples = pick_worked_examples(candidates, store, current_window)
            if examples:
                parts.append("Worked examples (routed to the same structural signal as this window):")
                for j, ex in enumerate(examples, 1):
                    parts.append(render_routed_example(ex, j))
    parts.append("--- END RETRIEVED CONTEXT ---")
    parts.append("Weigh this context as evidence; it may be imperfect. Decide from the "
                 "transactions themselves.")
    return "\n".join(parts)


def format_prompt_routed(window, tier: int = 1, store: dict = None, **fp_kwargs) -> str:
    """Single-pass prompt: format_prompt() with build_context_routed()'s
    context spliced in -- no neighbours, no retrieval search, no prior
    generation needed. This is the function training and live should both
    call going forward.

    store: optional dict {label -> list of TRAIN windows}, for tier3 worked
    examples (see pick_worked_examples). Omit to render tier3 without
    examples."""
    base = format_prompt(window, **fp_kwargs)
    ctx = build_context_routed(window, tier, store=store)
    if not ctx:
        return base
    marker = "\n\n--- WINDOW:"
    if marker in base:
        head, rest = base.split(marker, 1)
        return f"{head}\n\n{ctx}{marker}{rest}"
    return f"{base}\n\n{ctx}"


def format_prompt_routed_corrupt(window, tier: int, confusable_map: dict, store: dict = None,
                                  **fp_kwargs) -> str:
    """Causal-dependency check for the routed system: render the SAME tier's
    context block as format_prompt_routed(), but for the window's true
    label's CONFUSABLE label instead of whatever route() actually found --
    plausible-but-wrong context, not random (including a plausible-but-wrong
    worked example when store is given). If accuracy holds up close to the
    real tier3, the model isn't really using the retrieved content."""
    base = format_prompt(window, **fp_kwargs)
    true = str(window.get("label"))
    wrong = confusable_map.get(true, true)
    ctx = build_context_from_candidates([wrong], tier, store=store, current_window=window)
    if not ctx:
        return base
    marker = "\n\n--- WINDOW:"
    if marker in base:
        head, rest = base.split(marker, 1)
        return f"{head}\n\n{ctx}{marker}{rest}"
    return f"{base}\n\n{ctx}"


def format_prompt_raft(window, neighbours, train_windows_by_id, tier: int, **fp_kwargs) -> str:
    """format_prompt() with a retrieved-context block spliced in after the
    system instructions."""
    base = format_prompt(window, **fp_kwargs)
    ctx = build_context(neighbours or [], train_windows_by_id or {}, tier)
    if not ctx:
        return base
    marker = "\n\n--- WINDOW:"
    if marker in base:
        head, rest = base.split(marker, 1)
        return f"{head}\n\n{ctx}{marker}{rest}"
    return f"{base}\n\n{ctx}"
