"""Always-on prompt rules, separate from the routed knowledge block (prompt_builder.build_context_routed).

router.route() shows a label's disambiguation content only when its own heuristic already considers that label a plausible
candidate, so a rule placed there inherits the router's blind spots. The rules here are shown on EVERY window, regardless
of routing.

HARD_RULES contains one rule, for label 1 (Insertion). It is OFF in the released agent: there the learned rule texts of the
feedback loop are used (environment variable CLEAN_LOOP_RULES), and they are delivered through the knowledge block by
rag/learned_rules.py."""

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
}


def _clean_loop_rules():
    """Learned rule texts: if the environment variable CLEAN_LOOP_RULES points at a JSON file, the prompt-side rules come
    ONLY from that file (the built-in HARD_RULES are off). Each item:
      {"id": str, "cycle": int, "kind": "hard"|"routed", "labels": ["1"], "text": "..."}
    kind "hard" = always shown; kind "routed" = shown only when the candidate labels of router.route() for the window
    overlap "labels". Returns None when the variable is unset."""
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
    """Concatenates every entry in HARD_RULES into one block, in a fixed order. Returns None if HARD_RULES is empty or if
    CLEAN_LOOP_RULES is set."""
    if _clean_loop_rules() is not None:
        # the learned rules are delivered THROUGH the knowledge block (rag/learned_rules.py, called from
        # prompt_builder.build_context_from_candidates), not as a separate prompt wrapper
        return None
    if not HARD_RULES:
        return None
    return "\n\n".join(HARD_RULES[label] for label in sorted(HARD_RULES))
