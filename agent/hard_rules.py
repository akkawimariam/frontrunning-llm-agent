"""
hard_rules.py -- always-on prompt rules, deliberately separate from the
RAG/content_router mechanism (raft_prompt.build_context_routed).

Why a separate file instead of putting these in the routed KB content:
content_router.route() only shows a label's disambiguation content when
ITS OWN heuristic already thinks that label is a plausible candidate for
the window -- so a rule placed there inherits the router's blind spots.
The rules here are shown on EVERY window, unconditionally, regardless of
routing/family -- matching exactly how the label-1 rule was validated
(2026-09-29, parallel session, feedback_loop_ab/probe_explicit_
instruction_all.py): applied to every one of 121 logged mistakes with no
routing gate, no family gate.

Each rule here MUST be independently validated (a real before/after check
on real logged mistakes, like results/explicit_instruction_all_mistakes.
json) before being added -- this is NOT a place to dump general KB text.
Confirmed evidence so far:
  - label "1": 14/18 real false positives flipped to benign, and (2026-
    09-29, on the retrained v24_rehearsal2 adapter, feedback_loop_ab/
    check_label1_variants.py) net-positive on real true positives too
    ONCE label-7's rule is out of the picture (see below) -- 22/25 real
    label-1 attacks still correctly detected. SAFE, kept.
  - label "2": barely moved logged mistakes (1/38) and a follow-up
    worked-example attempt made it WORSE (0/37, some slid 2->7). NOT
    added here -- leave this one to confidence_gate.py's code-side
    post-hoc catch (already live); text-based instruction demonstrably
    does not fix label 2's confusion.
  - label "7": TRIED, then REMOVED (2026-09-29). The broader instruction
    fixed 24/62 (later 30/43 on the retrained adapter) logged false
    positives on its own -- looked promising in isolation. But
    feedback_loop_ab/check_label7_removal.py (on v24_rehearsal2) showed
    it barely helps once the retrain is already in place (FP fixed
    30/43 with the rule vs 29/43 without -- noise-level difference) and
    its OWN true-positive recall is bad either way (7/25 with it, 4/25
    without -- not the rule's fault). Meanwhile it was silently costing
    LABEL 1 a huge chunk of real detection as a side effect: label-1 true
    positives were 22/25 with the label-7 rule OUT, only 12/25 with it
    IN -- a cross-label regression from a rule that isn't even helping
    its own label much. Net call: remove it. Kept here, commented out,
    for provenance -- do not re-add without re-running BOTH checks
    (check_label1_variants.py AND check_label7_removal.py), since the
    interaction between simultaneous "mandatory, must-output-benign"
    rules turned out to be the real mechanism doing the damage, not
    label 7's wording specifically.
Label 2 specifically shares one structural shape with label 7 (a single
tx burning far more gas than its neighbors, often next to a same-gas-
price failure) that the model conflates with real evidence for either
label -- for label 2, more prompt text does not reliably fix this; it is
being addressed via retraining instead (train_feedback_correction.py).
Labels 0, 3, 4, 5, 6 are not represented here -- never had enough real
logged mistakes to validate a rule against (see the module docstring's
per-label table in the 2026-09-29 session notes).
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from typing import Dict, Optional

# label (as the model would emit it, e.g. "1") -> validated rule text.
# Order matters only for readability of the rendered block.
HARD_RULES: Dict[str, str] = {
    "1": """MANDATORY INSTRUCTION. Follow this rule exactly. It overrides the retrieved context and your first impression of the window.

Label 1 (Insertion) is allowed only when all of the following are true:
1. Three different transactions, in this exact chronological order: attacker, then victim, then profit (by block, then by transaction index). The victim must sit strictly between the other two.
2. The victim's sender is a different address from the attacker's sender.
3. The attacker transaction and the profit transaction share one non-native token contract, not merely ETH.
4. The profit transaction is present in this window.
If any one of those is missing, you must output label "benign". Do not output 1. Do not rename the roles to force the pattern.

FINAL CHECK before you write the JSON: verify order, distinct victim sender, shared token, and that the profit transaction is in the window. If any check fails, the label field is benign.""",
    # "7" removed 2026-09-29 -- see module docstring's "label 7" note.
    # Kept as a comment (not code) so it can't be accidentally re-added
    # by an editor uncommenting a line without reading why it's here:
    #
    # """MANDATORY INSTRUCTION. Follow this rule exactly. It overrides the retrieved context and your first impression of the window.
    #
    # Label 7 is allowed only when the transaction you name as attacker_tx is itself a liquidation. Check THAT transaction, not some other one in the window:
    # 1. Its outer function selector is a known liquidation call, OR
    # 2. That same transaction's logs contain a known liquidation event.
    # An ordinary token transfer (selector 0xa9059cbb) is not a liquidation. Any other non-liquidation call, with no liquidation event in that transaction, is not Label 7.
    # If you cannot point to the liquidation selector or the liquidation event on the attacker transaction, you must output label "benign". Do not output 7. Do not pick a different attack label to avoid this rule.
    #
    # FINAL CHECK before you write the JSON: look at the attacker transaction's selector and logs. If the liquidation evidence is absent, the label field is benign.
}


def _clean_loop_rules():
    """2026-09-30 clean-loop mode: if env CLEAN_LOOP_RULES points at a JSON file, the prompt-side rules
    come ONLY from that file (the built-in HARD_RULES below are OFF, so a clean run starts from zero
    rules and every rule in it was added by the feedback loop). Each item:
      {"id": str, "cycle": int, "kind": "hard"|"routed", "labels": ["1"], "text": "..."}
    kind "hard"   = always shown (like HARD_RULES); kind "routed" = shown only when content_router's
    candidate labels for the window overlap "labels" (like the knowledge-base disambiguation rules).
    Returns None when the env var is unset (normal behaviour, nothing changes)."""
    import os, json
    p = os.environ.get("CLEAN_LOOP_RULES")
    if not p:
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def render_hard_rules_block(window: Optional[dict] = None) -> Optional[str]:
    """Concatenates every entry in HARD_RULES into one block, in a fixed
    order. Returns None if HARD_RULES is empty (never happens today, but
    keeps callers safe if every rule is ever pulled). In clean-loop mode (env CLEAN_LOOP_RULES)
    renders only that file's rules; `window` is needed for kind="routed" rules."""
    if _clean_loop_rules() is not None:
        # clean-loop mode: the loop's rules are delivered THROUGH the RAG block (6-/learned_rag.py, called from
        # raft_prompt.build_context_from_candidates), not as a separate prompt wrapper; built-in rule is off too.
        return None
    if not HARD_RULES:
        return None
    return "\n\n".join(HARD_RULES[label] for label in sorted(HARD_RULES))
