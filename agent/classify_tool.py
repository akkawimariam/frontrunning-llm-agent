"""
classify_tool.py
=================
Phase 1 tool wrapper: classify_window(window) -> dict

REDESIGN NOTE (this cycle): this file now supports THREE call shapes,
all sharing the same cached model:

    classify_window(window, ...)                     -- single window,
        bare (no RAG), unchanged return shape from the original wrapper.
        Kept for backward compatibility (smoke tests, single-window
        debugging) -- internally now just a thin wrapper over
        classify_windows_batch([window], ...)[0].

    classify_windows_batch(windows, ...)              -- NEW. The fast
        lane's entry point: batches N windows into ONE generate() call,
        using the exact left-padding + shared prompt_tensor_len pattern
        already validated in evaluate_model.py's batched eval path (see
        that file's STEP 3 loop) -- not a new, unvalidated technique,
        just porting the one your own eval script already proved works.

    classify_window_with_rag(window, rag_context_block, ...) -- NEW. The
        escalation lane's entry point: prepends retrieved RAG context to
        the prompt before generation, mirroring evaluate_model.py's
        build_templated_prompt() exactly (same header format, same
        sanitize_rag_text() hash redaction) -- this is the mechanism
        that actually earned the tier1-gated 95.2% number; the live
        agent did NOT use this before this redesign (it only ever
        called bare classify_window() once, and treated RAG as a
        side-channel for the orchestrator's prose, never feeding it
        back into a real regeneration). This function closes that gap.

LOCKED CONSTANTS (do not make these configurable -- see project decision
log / chat history): these are the exact values the v12 training +
eval run used, and match the successful ~90% bare / ~95% Tier-1 numbers.
Silently drifting from these would feed the model a differently-shaped
window than it was trained on (see window_filtering.py's module
docstring for why that's a severe, easy-to-miss correctness bug).

    BASE_MODEL_ID              = "meta-llama/Llama-3.2-3B-Instruct"
    MAX_NORMAL_TXNS_ATTACK      = 0   (attack-labeled windows: NO normal
                                        transactions kept, only role-tagged)
    MAX_NORMAL_TXNS_BENIGN       = 5   (benign windows: up to 5 normals kept)
    REPETITION_PENALTY           = 1.0 (effectively disabled)
    NO_REPEAT_NGRAM_SIZE         = 0   (disabled)
    do_sample                    = False (greedy decode, matches eval)

RESOLVED THIS CYCLE (was a standing caveat, now measured):
validate_live_cap_assumption.py was run against the real v12 adapter +
200 sampled test windows (167 attack, 33 benign). Result: forcing the
BENIGN cap (5) onto attack windows -- the ORIGINAL live_mode=True
default -- collapsed attack-window accuracy from 0.9102 (replay-correct
cap) to 0.4611. Benign-window accuracy was UNCHANGED (1.0000 either way,
100% agreement across all 33 sampled) -- i.e. benign classification is
robust to either cap, attack classification is NOT, which is the
opposite asymmetry the original reasoning assumed. live_mode=True now
forces the ATTACK cap (0) instead, which the data support for both
classes. Caveat: the benign side of this rests on only 33 samples all
landing the same way -- strong directional evidence, not yet a large-N
confirmation; worth a bigger benign-focused validation run if this ever
becomes suspect again, but not blocking on it given how stark the
attack-side gap was.

NOTE on schema repair: applied in fast_lane after bare classify (see
fast_lane.py), not in classify_tool itself.

Model + adapter are loaded ONCE at import/first-call time and cached at
module level (_MODEL_CACHE) -- reloading the 3B model fresh on every
call would be far too slow for anything resembling near-real-time
monitoring, and there is no reason to reload it per-window or per-batch.

Usage:
    from classify_tool import load_classifier, classify_window, classify_windows_batch, classify_window_with_rag

    load_classifier(adapter_dir="full_scale_output_v12_final_adapter")

    # single window, bare (unchanged behavior)
    result = classify_window(window)

    # batched, bare -- fast lane
    results = classify_windows_batch([window1, window2, window3, window4])

    # single window, RAG-conditioned -- escalation lane
    result = classify_window_with_rag(window, rag_context_block="...")
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import paths as _paths_cfg   # training/ and rag/ are on sys.path through the bootstrap above

from prompt_format import format_prompt as format_prompt_role_stripped
from target_format import validate_target_json
from hard_rules import render_hard_rules_block

# ---------------------------------------------------------------------------
# LOCKED CONSTANTS -- see module docstring. Do not expose these as CLI/
# function args elsewhere in the agent codebase; every caller of
# classify_window()/classify_windows_batch() must get the SAME window
# shape the model was trained on.
# ---------------------------------------------------------------------------
BASE_MODEL_ID = _paths_cfg.BASE_MODEL_ID
MAX_NORMAL_TXNS_ATTACK = 0
MAX_NORMAL_TXNS_BENIGN = 5
MAX_NEW_TOKENS_DEFAULT = 1024   # matches typical eval runs; adjust only if
                                 # you confirm the v12 eval log used a
                                 # different value -- not verified from
                                 # the training script alone.
MAX_SEQ_LENGTH_DEFAULT = 17920   # matches evaluate_model.py default for v12 eval
REPETITION_PENALTY = 1.0
NO_REPEAT_NGRAM_SIZE = 0

# Batching knobs (speed/memory only; they never change the prompt or the
# decoding). 40000 padded tokens matches the offline eval's --token-budget.
_CLASSIFY_TOKEN_BUDGET = int(os.environ.get("RKW_CLASSIFY_TOKEN_BUDGET", "26000"))
_CLASSIFY_MAX_ROWS = int(os.environ.get("RKW_CLASSIFY_MAX_ROWS", "24"))

# Tier3 worked-example pool for the routed RAG path (reinstated 2026-09-22,
# picked by content_router's routed candidate label(s) -- see
# raft_prompt.pick_worked_examples). Must be a TRAIN split, matching whatever
# the deployed adapter was trained against, so live never shows a val/test
# window as one of its own examples. Loaded once, lazily, and cached at
# module level -- same pattern as _MODEL_CACHE.
_EXAMPLE_STORE_PATH = os.environ.get(
    "RKW_EXAMPLE_STORE_PATH",
    str(_paths_cfg.EXAMPLE_STORE),   # TRAIN split; identical windows to the original example store
)
_EXAMPLE_STORE_CACHE = None


def _get_example_store():
    global _EXAMPLE_STORE_CACHE
    if _EXAMPLE_STORE_CACHE is None:
        import json
        if os.path.exists(_EXAMPLE_STORE_PATH):
            raw = json.load(open(_EXAMPLE_STORE_PATH, encoding="utf-8"))
            by_label = {}
            for w in raw:
                by_label.setdefault(str(w.get("label")), []).append(w)
            _EXAMPLE_STORE_CACHE = by_label
        else:
            _EXAMPLE_STORE_CACHE = {}
    return _EXAMPLE_STORE_CACHE


_TX_ROLES_KEY = '"tx_roles"'
_LABEL_RE = re.compile(r'"label"\s*:\s*"?([0-9]|benign)')
_LABEL_DONE_RE = re.compile(r'"label"\s*:\s*"?([0-9]+|benign)[^0-9A-Za-z]')   # label value followed by a delimiter
_ROLE_RE = {k: re.compile(r'"%s"\s*:\s*(null|"(0x[0-9a-fA-F]+)")' % k) for k in ("attacker_tx", "victim_tx", "profit_tx", "oracle_tx")}
_SHOWN_TX_RE = re.compile(r'Transaction\s+(\d+):\s*\{"hash":\s*"(0x[0-9a-fA-F]{64})"')


def derive_tx_roles_text(head_text, prompt_text):
    """Complete a generation that stopped right before '"tx_roles"': tag each shown
    transaction from the four role hashes the model already wrote (attacker/victim/
    profit/oracle), everything else 'normal'. Verified 2026-09-21: identical to the
    model's own tx_roles in 582/588 (99.0%) of full generations for every label
    except L2 (where the model tags the whole attacker cluster, so L2 is never
    derived). Returns the full JSON text, or None if it cannot be derived safely."""
    import json

    shown = {int(i): h.lower() for i, h in _SHOWN_TX_RE.findall(prompt_text)}
    if not shown:
        return None
    roles = {}
    for k, rx in _ROLE_RE.items():
        m = rx.search(head_text)
        if not m:
            return None
        roles[k] = (m.group(2) or "").lower()
    derived = {}
    for i in sorted(shown):
        tag = "normal"
        for k, name in (("attacker_tx", "attacker"), ("victim_tx", "victim"), ("profit_tx", "profit"), ("oracle_tx", "oracle")):
            if roles[k] and roles[k] == shown[i]:
                tag = name
        derived[str(i)] = tag
    cut = head_text.index(_TX_ROLES_KEY)
    return head_text[:cut] + _TX_ROLES_KEY + ": " + json.dumps(derived) + chr(10) + "}"


def _generate_preemptible(model, tokenizer, inputs, max_new_tokens, stop_at_tx_roles=False, stop_after_label=False):
    """model.generate() (greedy, locked decode settings) that yields the GPU to
    the verdict lane. A StoppingCriteria polls gpu_serialize.verdict_pending()
    each decode step; if a verdict arrives, generation stops within one step
    and is RESTARTED FROM SCRATCH once the verdict work is done, so the
    returned tokens are those of a normal uninterrupted greedy generation.
    """
    import torch
    import gpu_serialize
    from transformers import StoppingCriteria, StoppingCriteriaList

    prompt_len = inputs["input_ids"].shape[1]

    class _StopAtTxRoles(StoppingCriteria):
        """Per row: stop once the text reaches '"tx_roles"' AND the row's label is known
        and is not L2 (L2 keeps generating: its cluster tags are not derivable)."""

        def __init__(self, n_rows):
            self.label = [None] * n_rows

        def __call__(self, input_ids, scores, **kwargs):
            out = []
            for r in range(input_ids.shape[0]):
                gen = input_ids[r, prompt_len:]
                if self.label[r] is None and gen.shape[0] >= 14:
                    m = _LABEL_RE.search(tokenizer.decode(gen[:24], skip_special_tokens=True))
                    self.label[r] = m.group(1) if m else "?"
                done = False
                if self.label[r] not in (None, "2", "?") and gen.shape[0] >= 30:
                    done = _TX_ROLES_KEY in tokenizer.decode(gen[-8:], skip_special_tokens=True)
                out.append(done)
            return torch.tensor(out, dtype=torch.bool, device=input_ids.device)

    class _StopAfterLabel(StoppingCriteria):
        """2026-10-05 (opt-in, default off): stop each row once its label value is complete
        ('"label": 6,' / '"label": "benign"'). A stopping criterion never alters logits, so every
        token produced is identical to the full greedy generation's first tokens -- the label is
        exact; only the rest of the JSON is not generated."""

        def __call__(self, input_ids, scores, **kwargs):
            out = []
            for r in range(input_ids.shape[0]):
                gen = input_ids[r, prompt_len:]
                out.append(bool(_LABEL_DONE_RE.search(tokenizer.decode(gen[-32:], skip_special_tokens=True)))
                           if gen.shape[0] >= 3 else False)
            return torch.tensor(out, dtype=torch.bool, device=input_ids.device)

    class _Preempt(StoppingCriteria):
        hit = False

        def __call__(self, input_ids, scores, **kwargs):
            if gpu_serialize.verdict_pending():
                self.hit = True
            return torch.full((input_ids.shape[0],), self.hit, dtype=torch.bool, device=input_ids.device)

    while True:
        crit = _Preempt()
        crits = [crit] + ([_StopAtTxRoles(inputs["input_ids"].shape[0])] if stop_at_tx_roles else [])
        if stop_after_label:
            crits.append(_StopAfterLabel())
        with torch.no_grad():
            with gpu_serialize.during_generate():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=REPETITION_PENALTY,
                    no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                    pad_token_id=tokenizer.pad_token_id,
                    stopping_criteria=StoppingCriteriaList(crits),
                )
        if not crit.hit:
            return out
        # preempted by the verdict lane: discard the partial output and retry


def _cache_dequantized_base(model):
    """Replace each frozen bnb Linear4bit by a plain bf16 Linear holding its
    dequantized weight (done once, at load). For any batch > 1 bitsandbytes
    already computes dequantize_4bit(W) -> bf16 matmul on EVERY forward; this
    just caches that exact tensor, so results are identical (verified
    2026-09-21: 20/20 identical generated texts) while decode steps drop from
    ~120-165 ms to ~76-80 ms. LoRA stays unmerged (merging would round the
    delta into bf16). Costs ~+4 GiB VRAM. Only the batch-1 decode step
    changes kernel (gemv -> dense matmul), a numerical-noise-level
    difference of the same kind as batching. RKW_BF16_BASE_CACHE=0 disables.
    """
    import torch
    import bitsandbytes as bnb

    n = 0
    for name, m in list(model.named_modules()):
        if not isinstance(m, bnb.nn.Linear4bit):
            continue
        w = bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state).to(torch.bfloat16)
        lin = torch.nn.Linear(
            w.shape[1], w.shape[0], bias=m.bias is not None, device=w.device, dtype=torch.bfloat16
        )
        lin.weight = torch.nn.Parameter(w, requires_grad=False)
        if m.bias is not None:
            lin.bias = torch.nn.Parameter(m.bias.data.to(torch.bfloat16), requires_grad=False)
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, lin)
        n += 1
    torch.cuda.empty_cache()
    print(f"[classify_tool] cached dequantized bf16 weights for {n} layers "
          f"({torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU)")


def _plan_micro_batches(lengths, token_budget, max_rows):
    """Group indices (shortest first) so rows*longest <= token_budget."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_rows or (len(cur) + 1) * lengths[i] > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches

# Resolve missing tx timestamps for the training-parity prompt via RPC
# (eth_getBlock per block). Set False for a genuinely RPC-free --classify-only
# historical replay (run_historical_replay does this): the tip cache has no
# timestamps, so leaving this on fires thousands of blocking calls mid-run.
RESOLVE_PROMPT_TIMESTAMPS = True

# Same tx-hash redaction as evaluate_model.py -- worked-example KB chunks
# (tier-3 cat5) contain concrete 64-char tx hashes; models copy those into
# predictions if left un-redacted (see evaluate_model.py's own comment on
# this, ~36% of predicted hashes were KB examples on an early tier3 run).
# Duplicated here VERBATIM rather than imported, matching this project's
# own established pattern (see consistency_tool.py's module docstring) of
# copying small, load-bearing logic rather than creating a cross-import
# dependency between the offline eval script and the live agent tools.
_TX_HASH_RE = re.compile(r"0x[a-fA-F0-9]{64}")


def sanitize_rag_text(text: str) -> str:
    """Replace full tx hashes in RAG context with a placeholder. Verbatim
    copy of evaluate_model.py's function of the same name -- see that
    file's comment for the full rationale."""
    if not text:
        return text
    return _TX_HASH_RE.sub("<TX_HASH>", text)


_MODEL_CACHE = {
    "tokenizer": None,
    "model": None,
    "adapter_dir": None,
}


def _apply_chat_template(tokenizer, prompt):
    """Wrap user prompt in Llama-3 Instruct chat format -- matches evaluate_model.py."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_classifier(adapter_dir, base_model_id=BASE_MODEL_ID, force_reload=False):
    """Loads base model + LoRA adapter FRESH (never the merged model --
    per the project's own hard-won lesson: merge_and_unload() on a 4-bit
    model was directly verified to produce different, broken behavior
    from the real adapter). Caches at module level so repeated calls
    (e.g. from the fast-lane batch consumer processing many windows)
    don't reload the model every time.

    Unchanged from the original file except for this docstring note:
    tokenizer.padding_side = "left" here is what makes
    classify_windows_batch()'s batched generation below correct -- it
    was already required for correctness even at batch size 1, so no
    change was needed to enable batching, only to actually USE it.
    """
    if (
        not force_reload
        and _MODEL_CACHE["model"] is not None
        and _MODEL_CACHE["adapter_dir"] == adapter_dir
    ):
        return _MODEL_CACHE["tokenizer"], _MODEL_CACHE["model"]

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    print(f"[classify_tool] Loading base model ({base_model_id}) + adapter ({adapter_dir})...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # LEFT padding required for correct causal-LM generation alignment --
    # matches evaluate_model.py exactly, and is the SAME requirement that
    # makes batched generation below correct (all rows share one prompt
    # tensor width; real tokens sit on the right so generated tokens
    # begin at the same shared index for every row).
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    if os.environ.get("RKW_BF16_BASE_CACHE", "1") != "0":
        _cache_dequantized_base(model)
    if hasattr(model, "config"):
        model.config.use_cache = True
    if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
        model.base_model.config.use_cache = True

    print(f"[classify_tool] Model loaded. Adapter: {adapter_dir}")
    _MODEL_CACHE["tokenizer"] = tokenizer
    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["adapter_dir"] = adapter_dir
    return tokenizer, model


def _resolve_model(adapter_dir):
    if adapter_dir is None and _MODEL_CACHE["model"] is None:
        raise ValueError(
            "No model loaded and no adapter_dir given. Call "
            "load_classifier(adapter_dir=...) first, or pass adapter_dir= on this call."
        )
    if adapter_dir is not None:
        return load_classifier(adapter_dir)
    return _MODEL_CACHE["tokenizer"], _MODEL_CACHE["model"]


def _is_role_blank(window):
    """True iff no transaction carries any role tag (None/absent/"normal"
    do not count as tags). Live never-labeled windows are role-blank;
    labeled replay windows are not, even when every remaining normal is
    already capped away -- they still have attacker/victim/etc. tags.
    """
    for tx in window.get("transactions") or []:
        role = tx.get("role")
        if role not in (None, "normal"):
            return False
    return True


SELF_FLAG_PROMPT_ADDENDUM = """
5. ALSO set these optional fields (do not omit the required fields above):
  "self_flagged_uncertain": <true or false>,
  "self_flag_reason": <short string or null>
Set self_flagged_uncertain=true ONLY if YOU believe this window needs deeper
investigation (ambiguous pattern, incomplete attack legs, competing labels,
or low confidence in your own verdict) -- independent of whether the JSON
roles look structurally complete. Prefer false when you are confident.
"""


def extract_self_flag(parsed) -> tuple:
    """Parse optional self-flag fields. Missing/malformed -> (False, None).

    Never raises; never blocks the pipeline.
    """
    if not isinstance(parsed, dict):
        return False, None
    raw = parsed.get("self_flagged_uncertain", False)
    if isinstance(raw, bool):
        flagged = raw
    elif isinstance(raw, str):
        flagged = raw.strip().lower() in ("true", "1", "yes")
    elif isinstance(raw, (int, float)):
        flagged = bool(raw)
    else:
        flagged = False
    reason = parsed.get("self_flag_reason")
    if reason is not None and not isinstance(reason, str):
        reason = str(reason) if reason else None
    if isinstance(reason, str):
        reason = reason.strip() or None
    return flagged, reason


def _prepare_prompt_only_window(
    window,
    *,
    live_mode: bool,
    enrich_missing_transfers: bool = False,
):
    """Build a deep-copied window used ONLY for ``format_prompt``.

    Gate, publish bars, and escalation heuristics must consume the original
    ``window`` argument unchanged (real gas, full tx list). Parity
    normalization applies here only — never in-place on the live window.
    """
    if not (live_mode and _is_role_blank(window)):
        return window

    import live_window_filter
    import prompt_parity

    prompt_src = prompt_parity.normalize_window_for_training_prompt(
        window,
        rpc_url=getattr(__import__("chain_tool"), "RPC_URL_ENV_VAR", None),
        enrich_missing_transfers=enrich_missing_transfers,
        resolve_timestamps=RESOLVE_PROMPT_TIMESTAMPS,
    )
    return live_window_filter.prepare_role_blank_prompt_window(prompt_src)


def count_live_prompt_transactions(window) -> int:
    """Tx count the model actually sees (matches ``--- WINDOW: N transactions ---``)."""
    prompt = _build_prompt_for_window(window, live_mode=True)
    m = re.search(r"--- WINDOW: (\d+) transactions ---", prompt)
    return int(m.group(1)) if m else 0


def list_live_prompt_transactions(window) -> list:
    """Hashes of the transactions the model actually sees, in prompt order.

    Used by replay analysis (leg-preservation, component-loss decomposition):
    lets the analyzer compare the packed prompt against the labeled roles
    without re-deriving the pack.
    """
    prompt = _build_prompt_for_window(window, live_mode=True)
    body = prompt
    if "--- WINDOW:" in body and "--- END OF WINDOW ---" in body:
        body = body.split("--- WINDOW:", 1)[1].split("--- END OF WINDOW ---", 1)[0]
    return re.findall(r'"hash":\s*"(0x[a-fA-F0-9]{64})"', body)


def _build_prompt_for_window(
    window, live_mode, rag_context_block=None, rag_tier=None, request_self_flag=False,
    splice_at_window_marker=False, lessons_block=None, lessons_placement="before_window",
):
    """Shared prompt construction for both the bare and RAG-conditioned
    paths, so the max-normal-cap logic (and its live_mode caveat) only
    lives in one place.

    rag_context_block, when given, is prepended with the SAME header
    format evaluate_model.py's build_templated_prompt() uses -- this is
    what makes classify_window_with_rag() a faithful reproduction of the
    mechanism that earned tier1-gated's 95.2%, not a new, unvalidated
    variant of it.

    splice_at_window_marker: 2026-09-22 routed-RAG parity fix. The default
    (False) is the ESCALATION-lane behaviour above: prepend rag_context_block
    at the very top of the prompt, wrapped in an extra
    "--- RETRIEVED CONTEXT (Tier N) ---" header, because escalation_retrieval
    hands back bare chunk text with no header of its own.

    Pass True for the routed single-pass path (rag_context_block ==
    raft_prompt.build_context_routed(...) output): that text is ALREADY a
    complete, self-headered block ("--- RETRIEVED CONTEXT ---" ...
    "--- END RETRIEVED CONTEXT ---" + the trailing evidence-weighing line).
    Wrapping it again produced a doubled header, and prepending at the top
    put it BEFORE the system instructions -- training's
    raft_prompt.format_prompt_routed always splices it AFTER them, right
    before "--- WINDOW:". True matches that exactly (same marker, same
    position, no added header, no tier number in the text the model sees --
    training never showed tier numbers either).

    live_mode cap: MEASURED (validate_live_cap_assumption.py, see module
    docstring's "RESOLVED THIS CYCLE" note) -- forces the ATTACK cap (0),
    not the benign cap. Forcing the benign cap here previously collapsed
    real attack-window accuracy from 0.91 to 0.46 in a 200-window sample;
    the attack cap left benign accuracy unchanged (1.00 either way).

    Role-blank + live_mode: v2 evidence pack via live_window_filter
    (pseudo-tag + max_normal_attack=0 + resource_key tie-break).
    Parity normalization runs on a prompt-only deep copy; the ``window``
    dict passed to confidence_gate / publish bars is never modified.

    request_self_flag: when True, append optional self_flagged_uncertain
    fields to the schema instructions (zero-shot addendum -- not in the
    training target). Missing/malformed self-flag at parse time = False.
    """
    if live_mode and _is_role_blank(window):
        prepared = _prepare_prompt_only_window(
            window, live_mode=True, enrich_missing_transfers=False
        )
        prompt = format_prompt_role_stripped(
            prepared,
            max_normal_transactions=None,
            max_normal_attack=MAX_NORMAL_TXNS_ATTACK,
            max_normal_benign=None,
        )
    elif live_mode:
        prompt = format_prompt_role_stripped(
            window,
            max_normal_transactions=None,
            max_normal_attack=MAX_NORMAL_TXNS_ATTACK,
            max_normal_benign=MAX_NORMAL_TXNS_ATTACK,
        )
    else:
        prompt = format_prompt_role_stripped(
            window,
            max_normal_transactions=None,
            max_normal_attack=MAX_NORMAL_TXNS_ATTACK,
            max_normal_benign=MAX_NORMAL_TXNS_BENIGN,
        )

    if request_self_flag:
        # Insert addendum before the final "Respond with..." line when present.
        marker = "Respond with the JSON object now:"
        if marker in prompt:
            prompt = prompt.replace(
                marker,
                SELF_FLAG_PROMPT_ADDENDUM.strip() + "\n\n" + marker,
            )
        else:
            prompt = prompt + "\n\n" + SELF_FLAG_PROMPT_ADDENDUM.strip()

    if rag_context_block is not None and splice_at_window_marker:
        # Routed path: byte-for-byte the same splice raft_prompt.py's
        # format_prompt_routed/format_prompt_raft perform at train time.
        sanitized = sanitize_rag_text(rag_context_block)
        marker = "\n\n--- WINDOW:"
        if marker in prompt:
            head, rest = prompt.split(marker, 1)
            prompt = f"{head}\n\n{sanitized}{marker}{rest}"
        else:
            prompt = f"{prompt}\n\n{sanitized}"
    elif rag_context_block is not None:
        header = f"--- RETRIEVED CONTEXT (Tier {rag_tier}) ---" if rag_tier is not None \
            else "--- RETRIEVED CONTEXT ---"
        sanitized = sanitize_rag_text(rag_context_block)
        prompt = f"{header}\n{sanitized}\n\n{prompt}"

    if lessons_block:
        # Feedback-loop lessons (see lesson_store.py, memory
        # feedback-loop-design.md). OFF by default everywhere
        # (lessons_block is None unless a caller explicitly opts in via
        # apply_lessons=True), so this never changes existing behavior on
        # its own.
        #
        # lessons_placement="before_window" (default): appended AFTER
        # whatever RAG content was just spliced in above, still before
        # "--- WINDOW:" -- buried ahead of ~8k+ chars of window/RAG
        # content and the transactions themselves.
        #
        # lessons_placement="before_response" (2026-09-29, cheap variant
        # tried after the first live demo run showed a 94.7% repeat-
        # violation rate with before_window placement -- i.e. the model
        # ignored the note almost every time): placed as the LAST thing
        # before "Respond with the JSON object now:", right at the point
        # generation starts, past the window's own transactions. Testing
        # whether proximity to the decision, not just presence somewhere
        # in the prompt, matters for whether the model actually uses it.
        sanitized_lessons = sanitize_rag_text(lessons_block)
        if lessons_placement == "before_response":
            resp_marker = "Respond with the JSON object now:"
            if resp_marker in prompt:
                head, rest = prompt.rsplit(resp_marker, 1)
                prompt = f"{head}{sanitized_lessons}\n\n{resp_marker}{rest}"
            else:
                prompt = f"{prompt}\n\n{sanitized_lessons}"
        else:
            marker = "\n\n--- WINDOW:"
            if marker in prompt:
                head, rest = prompt.split(marker, 1)
                prompt = f"{head}\n\n{sanitized_lessons}{marker}{rest}"
            else:
                prompt = f"{prompt}\n\n{sanitized_lessons}"

    # 2026-09-29: always-on hard rules -- see hard_rules.py's module
    # docstring for why these are deliberately OUTSIDE the RAG/routing
    # mechanism (content_router.route() only shows a label's content when
    # its own heuristic already suspects that label; a rule placed there
    # inherits the router's blind spots). Applied last (wraps the fully-
    # built prompt, RAG/lessons included) and in the SAME two spots the
    # validated probe used: prepended at the very start, and again right
    # before generation starts.
    hard_rules_block = render_hard_rules_block(window)
    if hard_rules_block:
        prompt = hard_rules_block + "\n\n" + prompt
        resp_marker = "Respond with the JSON object now:"
        if resp_marker in prompt:
            prompt = prompt.replace(resp_marker, hard_rules_block + "\n\n" + resp_marker, 1)

    return prompt


def _normalize_python_none(text):
    """2026-10-01: after feedback-loop retrains the model occasionally writes the Python literal None for the
    (loss-masked) explanation field of a benign verdict -- '"explanation": None' -- which is not valid JSON and made an
    otherwise normal benign answer count as a parse failure (66/800 audit windows). Treat it as JSON null.
    Only rewrites a bare None immediately after a JSON key colon; leaves everything else untouched."""
    import re
    if not isinstance(text, str):
        return text
    return re.sub(r'("[A-Za-z_]+"\s*:\s*)None\b', lambda m: m.group(1) + "null", text)


def _parse_generated_text(generated_text):
    generated_text = _normalize_python_none(generated_text)
    is_valid_strict, parsed_strict, err_strict = validate_target_json(generated_text)
    is_valid_lenient, parsed_lenient, err_lenient = validate_target_json(
        generated_text, allow_null_explanation=True, allow_missing_tx_roles=True
    )
    parsed = parsed_strict if is_valid_strict else parsed_lenient
    error = None if (is_valid_strict or is_valid_lenient) else (err_strict or err_lenient)
    self_flagged, self_flag_reason = extract_self_flag(parsed)
    return {
        "raw_text": generated_text,
        "parsed": parsed,
        "is_valid_strict": is_valid_strict,
        "is_valid_lenient": is_valid_lenient,
        "parse_error": error,
        "self_flagged_uncertain": self_flagged,
        "self_flag_reason": self_flag_reason,
    }


def classify_windows_batch(
    windows,
    adapter_dir=None,
    max_new_tokens=MAX_NEW_TOKENS_DEFAULT,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
    live_mode=False,
    request_self_flag=False,
    token_budget=None,
    max_rows=None,
    derive_tx_roles=False,
    routed_context_tier=None,
    apply_lessons=False,
    lesson_store_obj=None,
    lessons_placement="before_window",
    lessons_style="descriptive",
    stop_after_label=False,
):
    """NEW (this redesign cycle) -- the fast lane's real entry point.

    stop_after_label (2026-10-05, default False): stop generation as soon as the label value is
    complete. Exact for the label (greedy; stopping never changes produced tokens); the rest of
    the JSON (roles, explanation) is not produced -- callers needing it regenerate in full.

    apply_lessons / lesson_store_obj: feedback-loop lessons (see
    lesson_store.py, memory feedback-loop-design.md). OFF by default --
    when True, each window's per-family lessons (from lesson_store_obj, or
    a freshly loaded default store if not given) are appended to its
    prompt after any RAG content. Never changes anything unless a caller
    explicitly opts in.

    derive_tx_roles: stop each non-L2 row at '"tx_roles"' and build the tags from the
    row's own role hashes (see derive_tx_roles_text) instead of generating them.

    routed_context_tier: 2026-09-21 single-pass RAG. When set (1/2/3), each
    window's context is computed from its OWN transactions via
    raft_prompt.build_context_routed() -- content_router.route() picks
    candidate labels from structural features (no metadata, no prior model
    call, no embedding search), so this is one generate() call, same as
    bare, not the old bare-then-reclassify escalation pattern. At tier>=3
    this also attaches worked examples from _get_example_store(), picked by
    the same routed candidate label(s) (2026-09-22 reinstatement -- see
    raft_prompt.pick_worked_examples). None (default) keeps the current
    bare behaviour unchanged.

    token_budget / max_rows: length-aware micro-batching. The input list is
    sorted by prompt length and split so each generate() call has at most
    ``max_rows`` rows and ``rows * longest_prompt <= token_budget`` padded
    tokens (a single over-budget window runs alone). Results are returned in
    the input order. token_budget=0 restores one generate() for the whole
    list. Defaults come from RKW_CLASSIFY_TOKEN_BUDGET / RKW_CLASSIFY_MAX_ROWS.


    Classifies a LIST of windows in ONE model.generate() call, using the
    exact batching pattern evaluate_model.py already validated (left
    padding -> all rows share one prompt tensor width -> generated
    tokens for every row begin at that same shared index -> decode
    row_i as gen_ids[row_i][prompt_tensor_len:]). This is not a new,
    unvalidated technique -- it's the same one your own offline eval
    script has been using for its --eval-batch-size runs; this function
    just makes it available for live, near-real-time use instead of only
    an offline batch-eval CLI.

    Args:
        windows: list of raw window dicts (same shape classify_window()
            already expects -- must NOT have "role"/"roles" pre-stripped).
        adapter_dir / max_new_tokens / max_seq_length / live_mode: same
            meaning as classify_window()'s equivalent arguments, applied
            uniformly to every window in the batch. Mixing live_mode
            per-window within one batch is NOT supported here (call
            classify_windows_batch() separately per live_mode value if
            you ever need both in flight at once -- unlikely in
            practice, since the fast lane only ever runs one mode).
        request_self_flag: if True, ask for optional self_flagged_uncertain
            in the same classify JSON (additive escalation signal). Default
            False preserves locked eval prompts; enable from fast lane /
            validation when measuring the self-flag signal.

    Returns:
        list of dicts, same shape as classify_window()'s single return
        value, one per input window, in the SAME ORDER as `windows`.
        Always includes self_flagged_uncertain / self_flag_reason
        (False/None when not requested or missing/malformed).
    """
    if not windows:
        return []

    import torch

    tokenizer, model = _resolve_model(adapter_dir)

    lessons_blocks = [None] * len(windows)
    if apply_lessons:
        import lesson_store

        store = lesson_store_obj if lesson_store_obj is not None else lesson_store.load_store()
        lessons_blocks = [
            lesson_store.render_lessons_block(store, lesson_store.window_family(w), style=lessons_style)
            for w in windows
        ]

    if routed_context_tier:
        from prompt_builder import build_context_routed

        example_store = _get_example_store() if routed_context_tier >= 3 else None
        prompts = [
            _build_prompt_for_window(
                w, live_mode=live_mode, request_self_flag=request_self_flag,
                rag_context_block=build_context_routed(w, routed_context_tier, store=example_store) or None,
                rag_tier=routed_context_tier,
                splice_at_window_marker=True,
                lessons_block=lb, lessons_placement=lessons_placement,
            )
            for w, lb in zip(windows, lessons_blocks)
        ]
    else:
        prompts = [
            _build_prompt_for_window(
                w, live_mode=live_mode, request_self_flag=request_self_flag, lessons_block=lb,
                lessons_placement=lessons_placement,
            )
            for w, lb in zip(windows, lessons_blocks)
        ]
    templated_prompts = [_apply_chat_template(tokenizer, p) for p in prompts]

    n = len(windows)
    # Length-aware micro-batching (speed/memory only -- prompts and decoding
    # are untouched). One padded 5k-token window in a batch of 16 pads every
    # row to 5k and spills VRAM to system RAM (measured 2026-09-21: 23 GiB
    # peak, 5.3 s/window); grouping similar lengths under a padded-token
    # budget kept the same 16 windows at 12.7 GiB and 3.0 s/window.
    token_budget = _CLASSIFY_TOKEN_BUDGET if token_budget is None else token_budget
    max_rows = _CLASSIFY_MAX_ROWS if max_rows is None else max_rows
    if token_budget > 0 and n > 1:
        lengths = [
            len(ids)
            for ids in tokenizer(
                templated_prompts, truncation=True, max_length=max_seq_length
            )["input_ids"]
        ]
        micro_batches = _plan_micro_batches(lengths, token_budget, max_rows)
    else:
        micro_batches = [list(range(n))]

    # Lock only around generate -- tokenize / decode / parse stay outside
    # so escalation CPU work (and other lanes) can interleave between calls.
    import gpu_serialize
    import time as _time

    results = [None] * n
    for mb in micro_batches:
        inputs = tokenizer(
            [templated_prompts[i] for i in mb],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        ).to(model.device)
        # With left padding, every row shares the same prompt tensor width --
        # generated tokens for ALL rows begin at this one shared index.
        prompt_tensor_len = inputs["input_ids"].shape[1]

        t_tok = _time.monotonic()
        t_gen0 = _time.monotonic()
        gen_ids = _generate_preemptible(model, tokenizer, inputs, max_new_tokens, stop_at_tx_roles=derive_tx_roles,
                                        stop_after_label=stop_after_label)
        t_gen1 = _time.monotonic()

        gen_s = t_gen1 - t_gen0
        tokenize_s = t_gen0 - t_tok
        for row, i in enumerate(mb):
            generated_text = tokenizer.decode(
                gen_ids[row][prompt_tensor_len:], skip_special_tokens=True
            ).strip()
            derived_flag = False
            if derive_tx_roles and _TX_ROLES_KEY in generated_text:
                m_lab = _LABEL_RE.search(generated_text)
                if m_lab and m_lab.group(1) != "2":
                    full_text = derive_tx_roles_text(generated_text, prompts[i])
                    if full_text is not None:
                        generated_text, derived_flag = full_text, True
            parsed = _parse_generated_text(generated_text)
            parsed["_classify_timing"] = {"tx_roles_derived": derived_flag, 
                "tokenize_s": round(tokenize_s, 4),
                "generate_s": round(gen_s, 4),
                "generate_amortized_s": round(gen_s / max(len(mb), 1), 4),
                "batch_size": len(mb),
            }
            results[i] = parsed
        del gen_ids, inputs
    return results


_VERDICT_STATE = {"prefix_text": None, "prefix_ids": None, "prefix_kv": None}
_VERDICT_SPACE, _VERDICT_QUOTE = 220, 330          # ' ' then digit (attack) | ' "' (benign)
_VERDICT_DIGITS = list(range(15, 23))              # token ids of '0'..'7'


def _verdict_prefix_kv(model, tokenizer, templated):
    """KV cache of the FIXED instruction block that starts every prompt (everything
    before the first '--- WINDOW:' marker), computed once and reused. Returns
    (prefix_ids, kv) or (None, None) when the marker is absent. Each window is
    later checked to start with exactly these token ids; if not it simply runs
    without the prefix, so a template change can never silently corrupt results."""
    import torch

    marker = "--- WINDOW:"
    idx = templated[0].find(marker)
    if idx < 0:
        return None, None
    prefix_text = templated[0][:idx]
    if _VERDICT_STATE.get("prefix_text") != prefix_text:
        pids = tokenizer(prefix_text)["input_ids"]
        with torch.no_grad():
            out = model(input_ids=torch.tensor([pids], device=model.device), use_cache=True, logits_to_keep=1)
        _VERDICT_STATE.update(prefix_text=prefix_text, prefix_ids=pids, prefix_kv=out.past_key_values)
    return _VERDICT_STATE["prefix_ids"], _VERDICT_STATE["prefix_kv"]


def classify_verdicts_batch(
    windows,
    adapter_dir=None,
    live_mode=True,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
    token_budget=None,
    max_rows=None,
    use_prefix_cache=True,
    priority=True,
    apply_lessons=False,
    lesson_store_obj=None,
    lessons_placement="before_window",
    lessons_style="descriptive",
):
    """VERDICT-FIRST pass: the label the model would write, WITHOUT generating
    the rest of the JSON. Every output starts ``{\\n  "label":`` then ' "' (benign)
    or ' ' + a digit (attack), so one teacher-forced forward over
    prompt + '{\\n  "label":' (+ ' ') gives the same first tokens as greedy
    generation (argmax at the label position). Cost is prefill only
    (~0.3-0.5 s/window vs ~3 s for the full JSON).

    Returns, per window (input order): {"label": "benign"|"0".."7"|None,
    "p_label": float|None, "resolved": bool}. resolved=False means the argmax
    token was not a label token (caller should fall back to full generation).
    use_prefix_cache=True (default) reuses the KV of the fixed instruction block.
    Validated 2026-09-21 against a batch-of-1 no-prefix reference on 136 live
    windows: 0-1 label flips (same single borderline window as ordinary
    batching), mean |p| difference <0.01. Fastest mode is max_rows=1 (no
    padding at all): ~0.35 s/window.
    """
    import copy
    import torch

    if not windows:
        return []
    tokenizer, model = _resolve_model(adapter_dir)
    forced = tokenizer('{\n  "label":', add_special_tokens=False)["input_ids"] + [_VERDICT_SPACE]

    lessons_blocks = [None] * len(windows)
    if apply_lessons:
        import lesson_store

        store = lesson_store_obj if lesson_store_obj is not None else lesson_store.load_store()
        lessons_blocks = [
            lesson_store.render_lessons_block(store, lesson_store.window_family(w), style=lessons_style)
            for w in windows
        ]

    templated = [
        _apply_chat_template(
            tokenizer,
            _build_prompt_for_window(w, live_mode=live_mode, request_self_flag=False, lessons_block=lb,
                                      lessons_placement=lessons_placement),
        )
        for w, lb in zip(windows, lessons_blocks)
    ]
    ids_list = tokenizer(templated, truncation=True, max_length=max_seq_length)["input_ids"]
    n = len(windows)
    token_budget = _CLASSIFY_TOKEN_BUDGET if token_budget is None else token_budget
    max_rows = _CLASSIFY_MAX_ROWS if max_rows is None else max_rows

    pids = pkv = None
    if use_prefix_cache:
        pids, pkv = _verdict_prefix_kv(model, tokenizer, templated)
    plen = len(pids) if pids else 0
    has_prefix = [bool(pids) and ids_list[i][:plen] == pids for i in range(n)]

    results = [None] * n
    for grp_prefix in (True, False):
        idx = [i for i in range(n) if has_prefix[i] == grp_prefix]
        if not idx:
            continue
        off = plen if grp_prefix else 0
        lens = [len(ids_list[i]) - off + len(forced) for i in idx]
        for mb in _plan_micro_batches(lens, token_budget, max_rows):
            rows = [idx[j] for j in mb]
            seqs = [ids_list[i][off:] + forced for i in rows]
            S = max(len(s) for s in seqs)
            pad = tokenizer.pad_token_id
            input_ids = torch.tensor([[pad] * (S - len(s)) + s for s in seqs], device=model.device)
            suf_mask = torch.tensor([[0] * (S - len(s)) + [1] * len(s) for s in seqs], device=model.device)
            kwargs = {}
            if grp_prefix:
                attn = torch.cat([torch.ones(len(rows), off, dtype=suf_mask.dtype, device=model.device), suf_mask], 1)
                pos = (attn.cumsum(-1) - 1).clamp(min=0)[:, off:]
                cache = copy.deepcopy(pkv)
                cache.batch_repeat_interleave(len(rows))
                kwargs = dict(attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True)
            else:
                pos = (suf_mask.cumsum(-1) - 1).clamp(min=0)
                kwargs = dict(attention_mask=suf_mask, position_ids=pos, use_cache=False)
            import gpu_serialize

            with torch.no_grad():
                with (gpu_serialize.during_verdict() if priority else gpu_serialize.during_generate()):
                    lg = model(input_ids=input_ids, logits_to_keep=2, **kwargs).logits.float()
            lp1 = torch.log_softmax(lg[:, 0], -1)   # position after '{\n  "label":'
            lp2 = torch.log_softmax(lg[:, 1], -1)   # position after the forced ' '
            a1 = lp1.argmax(-1).tolist()
            a2 = lp2[:, _VERDICT_DIGITS].argmax(-1).tolist()
            a2_full = lp2.argmax(-1).tolist()
            for r, i in enumerate(rows):
                if a1[r] == _VERDICT_QUOTE:
                    results[i] = {"label": "benign", "p_label": float(lp1[r, _VERDICT_QUOTE].exp()), "resolved": True}
                elif a1[r] == _VERDICT_SPACE and a2_full[r] in _VERDICT_DIGITS:
                    d = a2[r]
                    results[i] = {"label": str(d), "p_label": float((lp1[r, _VERDICT_SPACE] + lp2[r, _VERDICT_DIGITS[d]]).exp()),
                                  "resolved": True}
                else:
                    results[i] = {"label": None, "p_label": None, "resolved": False}
            del lg, input_ids
    return results


def _prompt_tx_count(window, live_mode):
    """Number of transactions the model is actually shown for this window."""
    p = _build_prompt_for_window(window, live_mode=live_mode, request_self_flag=False)
    m = re.search(r"--- WINDOW:\s*(\d+)\s+transaction", p)
    return int(m.group(1)) if m else len(window.get("transactions") or [])


def _synth_benign_result(window, p_benign, live_mode):
    """Compact record for a window the model labels benign: same result shape as
    classify_windows_batch (so gate + report_builder run unchanged) but without
    generating the model's free-text write-up, which for benign windows is only a
    generic sentence and proves nothing. Roles null, every shown tx 'normal'."""
    import json

    n = _prompt_tx_count(window, live_mode)
    text = json.dumps({
        "label": "benign",
        "attacker_tx": None,
        "victim_tx": None,
        "profit_tx": None,
        "oracle_tx": None,
        "explanation": (
            f"Benign: the model's label-only verdict is benign (probability {p_benign:.2f}); "
            "no attack pattern was reported. A full write-up is not generated for benign windows."
        ),
        "tx_roles": {str(i): "normal" for i in range(1, n + 1)},
    })
    out = _parse_generated_text(text)
    out["_classify_timing"] = {"benign_shortcut": True, "p_benign": round(p_benign, 4)}
    return out


def classify_windows_batch_shortcut(
    windows,
    adapter_dir=None,
    max_new_tokens=MAX_NEW_TOKENS_DEFAULT,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
    live_mode=False,
    request_self_flag=False,
):
    """Label first, report together: every window gets its label from one prefill
    pass; only windows labelled non-benign (or unresolved) get the full JSON
    generation (unchanged classify_windows_batch). Benign windows get the compact
    record from _synth_benign_result. Same result shape/order as
    classify_windows_batch, no separate lane, no priority."""
    if not windows:
        return []
    if request_self_flag:  # self-flag needs the model's own JSON: no shortcut
        return classify_windows_batch(
            windows, adapter_dir=adapter_dir, max_new_tokens=max_new_tokens,
            max_seq_length=max_seq_length, live_mode=live_mode, request_self_flag=True,
        )
    verdicts = classify_verdicts_batch(
        windows, adapter_dir=adapter_dir, live_mode=live_mode, max_seq_length=max_seq_length,
        max_rows=1, use_prefix_cache=True, priority=False,
    )
    full_idx = [i for i, v in enumerate(verdicts) if (not v["resolved"]) or v["label"] != "benign"]
    results = [None] * len(windows)
    # Group by verdict: non-L2 windows stop at "tx_roles" (tags derived from the row's
    # own role hashes, 99% identical to the model's); L2 windows generate everything
    # (its attacker-cluster tags are not derivable). Same-kind rows batch together so
    # a batch can actually finish early.
    l2_idx = [i for i in full_idx if verdicts[i]["label"] == "2" or not verdicts[i]["resolved"]]
    other_idx = [i for i in full_idx if i not in set(l2_idx)]
    # derive is OFF by default: on live windows 6/44 derived tx_roles differed from the
    # model's own (14%, unexplained) for only a 1.21x speed-up. Set to True to enable.
    _derive = bool(int(os.environ.get("RKW_DERIVE_TX_ROLES", "0")))
    for idxs, derive in ((other_idx, _derive), (l2_idx, False)):
        if not idxs:
            continue
        full = classify_windows_batch(
            [windows[i] for i in idxs], adapter_dir=adapter_dir, max_new_tokens=max_new_tokens,
            max_seq_length=max_seq_length, live_mode=live_mode, request_self_flag=False,
            derive_tx_roles=derive,
        )
        for i, r in zip(idxs, full):
            r["_verdict_first"] = {"label": verdicts[i]["label"], "p_label": verdicts[i]["p_label"]}
            results[i] = r
    for i, v in enumerate(verdicts):
        if results[i] is None:
            results[i] = _synth_benign_result(windows[i], v["p_label"], live_mode)
    return results


def classify_window(
    window,
    adapter_dir=None,
    max_new_tokens=MAX_NEW_TOKENS_DEFAULT,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
    live_mode=False,
    request_self_flag=False,
):
    """Classifies a SINGLE window, bare (no RAG). UNCHANGED return shape
    and behavior from the original file -- kept for backward
    compatibility (smoke tests, single-window debugging, and
    validate_live_cap_assumption.py, which deliberately calls this one
    window at a time). Internally now just batch-of-one.
    """
    return classify_windows_batch(
        [window],
        adapter_dir=adapter_dir,
        max_new_tokens=max_new_tokens,
        max_seq_length=max_seq_length,
        live_mode=live_mode,
        request_self_flag=request_self_flag,
    )[0]


def classify_window_with_rag(
    window,
    rag_context_block,
    rag_tier=None,
    adapter_dir=None,
    max_new_tokens=MAX_NEW_TOKENS_DEFAULT,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
    live_mode=True,
):
    """NEW (this redesign cycle) -- the escalation lane's real entry
    point. Regenerates a SINGLE window's classification WITH retrieved
    RAG context actually in the prompt, mirroring
    evaluate_model.py's build_templated_prompt() exactly (same header
    text, same sanitize_rag_text() redaction).

    THIS is the mechanism that earned tier1-gated's 95.2% accuracy --
    a real second generation informed by retrieved evidence, not a
    label field patched after the fact by an external process reading
    the same text. Use this function's output directly as the
    escalation-lane verdict (mirroring evaluate_model.py's
    gate_rag_with_bare(): trust the RAG generation unless it disagrees
    with the bare result on a Family-A {0,3,4} pair, in which case fall
    back to the bare classify_window() result -- that gating decision
    lives in the escalation lane / confidence_gate, not here; this
    function's only job is to produce the RAG-conditioned generation
    itself, correctly.

    Args:
        window: raw window dict, same shape classify_window() expects.
        rag_context_block: str, the retrieved chunk text to prepend
            (already assembled by rag_tool.py's query functions --
            typically "\\n\\n---\\n\\n".join(chunk texts)). Hash
            redaction is applied HERE, not by the caller -- do not
            pre-sanitize before passing this in, or double-redaction
            (harmless but wasteful) will occur.
        rag_tier: optional int (1/2/3), used only for the header text
            shown to the model ("--- RETRIEVED CONTEXT (Tier N) ---"),
            matching evaluate_model.py's prompt format exactly.
        live_mode: defaults to True here (unlike classify_window(),
            which defaults to False) -- the escalation lane only ever
            runs against LIVE windows with no ground truth, so True is
            the correct default for this entry point specifically. Pass
            False explicitly if you're using this function in a REPLAY
            validation context (e.g. a future benchmark script measuring
            the RAG-conditioned path against labeled data).

    Returns:
        dict, same shape as classify_window()'s return value.
    """
    if not rag_context_block:
        raise ValueError(
            "classify_window_with_rag(): rag_context_block is empty -- "
            "use classify_window() for the bare (no-RAG) path instead."
        )

    import torch

    tokenizer, model = _resolve_model(adapter_dir)

    prompt = _build_prompt_for_window(
        window, live_mode=live_mode, rag_context_block=rag_context_block, rag_tier=rag_tier,
    )
    templated_prompt = _apply_chat_template(tokenizer, prompt)

    inputs = tokenizer(
        templated_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length,
    ).to(model.device)
    prompt_tensor_len = inputs["input_ids"].shape[1]

    gen_ids = _generate_preemptible(model, tokenizer, inputs, max_new_tokens)

    generated_text = tokenizer.decode(
        gen_ids[0][prompt_tensor_len:], skip_special_tokens=True
    ).strip()

    return _parse_generated_text(generated_text)


def generate_text(
    prompt,
    adapter_dir=None,
    max_new_tokens=256,
    max_seq_length=MAX_SEQ_LENGTH_DEFAULT,
):
    """Free-form generation with the loaded Llama+adapter (same decode
    settings as classify). Used for schema-constrained plan steps (e.g.
    retrieval-targeting JSON) that are NOT classification targets -- does
    not parse as label/tx_roles; returns the raw decoded string.
    """
    import torch
    import gpu_serialize

    tokenizer, model = _resolve_model(adapter_dir)
    templated_prompt = _apply_chat_template(tokenizer, prompt)
    inputs = tokenizer(
        templated_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length,
    ).to(model.device)
    prompt_tensor_len = inputs["input_ids"].shape[1]

    gen_ids = _generate_preemptible(model, tokenizer, inputs, max_new_tokens)

    return tokenizer.decode(
        gen_ids[0][prompt_tensor_len:], skip_special_tokens=True
    ).strip()


if __name__ == "__main__":
    # Smoke test, extended from the original file to also exercise the
    # new batched path: `python classify_tool.py <adapter_dir> <test_file.json> [window_index]`
    import sys
    import json

    if len(sys.argv) not in (3, 4):
        print("Usage: python classify_tool.py <adapter_dir> <test_file.json> [window_index]")
        sys.exit(1)

    adapter_dir_arg = sys.argv[1]
    test_file_arg = sys.argv[2]
    window_index = int(sys.argv[3]) if len(sys.argv) == 4 else 0

    with open(test_file_arg, "r", encoding="utf-8") as f:
        windows = json.load(f)

    if not windows:
        print("FATAL: test file is empty.")
        sys.exit(1)
    if window_index < 0 or window_index >= len(windows):
        print(f"FATAL: window_index {window_index} out of range (0..{len(windows)-1}).")
        sys.exit(1)

    print(f"Loaded {len(windows)} windows from {test_file_arg}.")

    print(f"\n=== single-window classify_window(window[{window_index}]) ===")
    result = classify_window(windows[window_index], adapter_dir=adapter_dir_arg)
    print(f"is_valid_strict:  {result['is_valid_strict']}")
    print(f"parsed label:     {result['parsed'].get('label') if result['parsed'] else None}")
    print(f"true label:       {windows[window_index].get('label')!r}")

    batch_end = min(window_index + 4, len(windows))
    batch = windows[window_index:batch_end]
    print(f"\n=== batched classify_windows_batch(window[{window_index}:{batch_end}]) "
          f"({len(batch)} windows) ===")
    batch_results = classify_windows_batch(batch, adapter_dir=adapter_dir_arg)
    for i, (w, r) in enumerate(zip(batch, batch_results)):
        pred = r["parsed"].get("label") if r["parsed"] else None
        print(f"  window[{window_index + i}]: predicted={pred!r} true={w.get('label')!r} "
              f"valid_strict={r['is_valid_strict']}")

    print("\nSmoke test complete -- compare the single-window result above against "
          "batch position 0's result; they should match exactly (same window, same "
          "prompt, same greedy decode -- batching must not change the answer).")