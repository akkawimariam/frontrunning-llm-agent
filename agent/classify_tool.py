"""Model calls of the agent: classify a window with the fine-tuned model. All entry points share one cached model.

classify_windows_batch(windows, ...)
    Batches N windows into ONE generate() call (left padding, shared prompt_tensor_len), as in the batched path of
    evaluate_model.py. With routed_context_tier the knowledge block is spliced into each prompt; this is the path of the
    released agent.

classify_window(window, ...)
    Single window, without retrieved knowledge: batch of one.

classify_window_with_rag(window, rag_context_block, ...)
    Single window with a given context block prepended, mirroring build_templated_prompt() of evaluate_model.py
    (same header format, same hash redaction by sanitize_rag_text()).

FIXED CONSTANTS (must match training; a differently shaped window would be out of distribution, see
window_filtering.py):

    BASE_MODEL_ID                = "meta-llama/Llama-3.2-3B-Instruct"
    MAX_NORMAL_TXNS_ATTACK       = 0   (attack-labelled windows)
    MAX_NORMAL_TXNS_BENIGN       = 5   (benign windows)
    REPETITION_PENALTY           = 1.0 (no effect)
    NO_REPEAT_NGRAM_SIZE         = 0   (disabled)
    do_sample                    = False (greedy decoding, as in the evaluation)

live_mode=True applies the ATTACK cap (0) when the label is unknown: attack windows are sensitive to the cap and benign
windows are not.

Model and adapter are loaded once and cached at module level (_MODEL_CACHE).

Usage:
    from classify_tool import load_classifier, classify_window, classify_windows_batch, classify_window_with_rag

    load_classifier(adapter_dir="models/adapter")
    result = classify_window(window)
    results = classify_windows_batch([window1, window2, window3, window4])
    result = classify_window_with_rag(window, rag_context_block="...")"""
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
# FIXED CONSTANTS: see the module docstring. Every caller must get the SAME window shape the model was trained on.
# ---------------------------------------------------------------------------
BASE_MODEL_ID = _paths_cfg.BASE_MODEL_ID
MAX_NORMAL_TXNS_ATTACK = 0
MAX_NORMAL_TXNS_BENIGN = 5
MAX_NEW_TOKENS_DEFAULT = 1024   # as in the evaluation runs
MAX_SEQ_LENGTH_DEFAULT = 17920   # as in evaluate_model.py
REPETITION_PENALTY = 1.0
NO_REPEAT_NGRAM_SIZE = 0

# Batching knobs (speed/memory only; they never change the prompt or the
# decoding). 40000 padded tokens matches the offline eval's --token-budget.
_CLASSIFY_TOKEN_BUDGET = int(os.environ.get("RKW_CLASSIFY_TOKEN_BUDGET", "26000"))
_CLASSIFY_MAX_ROWS = int(os.environ.get("RKW_CLASSIFY_MAX_ROWS", "24"))

# Tier-3 worked-example pool of the routed path (see prompt_builder.pick_worked_examples). Must be the TRAIN split, so
# that no validation or test window is shown as an example. Loaded once, lazily, and cached at module level.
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
    """Complete a generation that stopped right before the tx_roles field: tag each shown transaction from the four role
    hashes the model already wrote (attacker/victim/profit/oracle), everything else 'normal'. Identical to the model's own
    tx_roles in 582/588 (99.0%) of full generations for every label except L2 (where the model tags the whole attacker
    cluster, so L2 is never derived). Returns the full JSON text, or None if it cannot be derived safely."""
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
    """model.generate() (greedy, fixed decode settings) that yields the GPU to the verdict lane. A StoppingCriteria polls
    gpu_serialize.verdict_pending() at each decode step; if a verdict arrives, generation stops within one step and is
    RESTARTED FROM SCRATCH once the verdict work is done, so the returned tokens are those of an uninterrupted greedy
    generation."""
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
        """Opt-in: stop each row once its label value is complete ('"label": 6,' / '"label": "benign"'). A stopping criterion
        never alters logits, so every token produced is identical to the full greedy generation's first tokens: the label is
        exact, only the rest of the JSON is not generated."""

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
    """Replace each frozen bnb Linear4bit by a plain bf16 Linear holding its dequantized weight (done once, at load). For any
    batch > 1 bitsandbytes already computes dequantize_4bit(W) -> bf16 matmul on EVERY forward; this caches that exact
    tensor, so results are identical (20/20 identical generated texts) while decode steps drop from ~120-165 ms to
    ~76-80 ms. LoRA stays unmerged here (see lora_merge.py). Costs ~+4 GiB VRAM. Only the batch-1 decode step changes
    kernel (gemv -> dense matmul), a difference at the level of numerical noise. RKW_BF16_BASE_CACHE=0 disables."""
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

# Same tx-hash redaction as evaluate_model.py: worked examples in the knowledge
# (tier 3) contain concrete 64-char tx hashes, which the model would copy into its
# predictions if left un-redacted. Copied here so that the live agent does not
# import the offline evaluation script.
_TX_HASH_RE = re.compile(r"0x[a-fA-F0-9]{64}")


def sanitize_rag_text(text: str) -> str:
    """Replace full tx hashes in RAG context with a placeholder (same function
    as in evaluate_model.py)."""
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
    """Loads base model + LoRA adapter, unmerged (PEFT's merge_and_unload() on a 4-bit model changes the outputs). Cached at
    module level, so repeated calls don't reload the model.

    tokenizer.padding_side = "left" is required for the batched generation of classify_windows_batch()."""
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

    Gate, publish bars and the other checks must consume the original ``window`` argument (real gas, full tx list). Parity
    normalization applies to the copy only, never in place on the live window."""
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
    """Prompt construction shared by all paths, so that the max-normal cap logic lives in one place.

    rag_context_block, when given, is added to the prompt in one of two ways:

      splice_at_window_marker=False: prepended at the very top, wrapped in a "--- RETRIEVED CONTEXT (Tier N) ---" header as
      in build_templated_prompt() of evaluate_model.py; for bare chunk text without a header of its own.

      splice_at_window_marker=True: for the routed path, whose block (prompt_builder.build_context_routed()) already has
      its own header and end marker. It is placed AFTER the system instructions, right before "--- WINDOW:", exactly as
      prompt_builder.format_prompt_routed does for the training prompts, with no tier number in the text.

    live_mode: the label is unknown, so the ATTACK cap (0) is applied; benign windows are not sensitive to the cap (see
    the module docstring).

    Role-blank + live_mode: evidence pack via live_window_filter (pseudo-tag + max_normal_attack=0 + resource_key
    tie-break). Parity normalization runs on a prompt-only deep copy; the ``window`` dict passed to confidence_gate /
    publish bars is never modified.

    request_self_flag: when True, append optional self_flagged_uncertain fields to the schema instructions (zero-shot
    addendum, not in the training target). Missing/malformed self-flag at parse time = False."""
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
        # Routed path: the same splice as format_prompt_routed/format_prompt_raft of prompt_builder.py.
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
        # Feedback-loop lessons (see lesson_store.py), only when a caller opts in with apply_lessons=True.
        # lessons_placement="before_window": appended after the retrieved context, still before "--- WINDOW:".
        # lessons_placement="before_response": placed as the LAST thing before "Respond with the JSON object now:",
        # past the window's own transactions.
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

    # Always-on hard rules (see hard_rules.py), deliberately OUTSIDE the routing, which shows a label's content
    # only when its own heuristic already suspects that label. Applied last, around the fully built prompt: at the
    # very start, and again right before generation starts.
    hard_rules_block = render_hard_rules_block(window)
    if hard_rules_block:
        prompt = hard_rules_block + "\n\n" + prompt
        resp_marker = "Respond with the JSON object now:"
        if resp_marker in prompt:
            prompt = prompt.replace(resp_marker, hard_rules_block + "\n\n" + resp_marker, 1)

    return prompt


def _normalize_python_none(text):
    """The model occasionally writes the Python literal None for the (loss-masked) explanation field of a benign verdict
    ('"explanation": None'), which is not valid JSON. Treat it as JSON null. Only rewrites a bare None immediately after a
    JSON key colon; leaves everything else untouched."""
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
    """Classifies a LIST of windows in ONE model.generate() call per micro-batch (left padding, so all rows share one prompt
    width and generated tokens begin at the same index), as in the batched path of evaluate_model.py.

    stop_after_label: stop generation as soon as the label value is complete. Exact for the label (greedy; stopping never
    changes produced tokens); the rest of the JSON (roles, explanation) is not produced.

    apply_lessons / lesson_store_obj: feedback-loop lessons (see lesson_store.py), off by default. When True, each window's
    per-family lessons (from lesson_store_obj, or a freshly loaded default store) are added to its prompt.

    derive_tx_roles: stop each non-L2 row at '"tx_roles"' and build the tags from the row's own role hashes (see
    derive_tx_roles_text) instead of generating them.

    routed_context_tier: when set (1/2/3), each window's context is computed from its OWN transactions by
    prompt_builder.build_context_routed(): router.route() picks candidate labels from structural features, without
    metadata, a prior model call or an embedding search. Tier 3 also attaches worked examples from _get_example_store(),
    picked by the same candidate labels. None (default) = no retrieved context.

    token_budget / max_rows: length-aware micro-batching. The input list is sorted by prompt length and split so each
    generate() call has at most ``max_rows`` rows and ``rows * longest_prompt <= token_budget`` padded tokens (a single
    over-budget window runs alone). Results are returned in the input order. token_budget=0 = one generate() for the whole
    list. Defaults come from RKW_CLASSIFY_TOKEN_BUDGET / RKW_CLASSIFY_MAX_ROWS.

    Args:
        windows: list of raw window dicts (same shape classify_window() expects; must NOT have "role"/"roles"
            pre-stripped).
        adapter_dir / max_new_tokens / max_seq_length / live_mode: as in classify_window(), applied uniformly to every
            window in the batch.
        request_self_flag: if True, ask for optional self_flagged_uncertain in the same JSON. Default False keeps the
            evaluation prompt.

    Returns:
        list of dicts, same shape as classify_window()'s return value, one per input window, in the SAME ORDER as
        `windows`. Always includes self_flagged_uncertain / self_flag_reason (False/None when not requested or
        missing/malformed)."""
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
    # Length-aware micro-batching (speed/memory only; prompts and decoding are untouched). One padded 5k-token
    # window in a batch of 16 pads every row to 5k and spills VRAM to system RAM (23 GiB peak, 5.3 s/window);
    # grouping similar lengths under a padded-token budget keeps the same 16 windows at 12.7 GiB and 3.0 s/window.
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
    """VERDICT-FIRST pass: the label the model would write, WITHOUT generating the rest of the JSON. Every output starts
    ``{\\n  "label":`` then ' "' (benign) or ' ' + a digit (attack), so one teacher-forced forward over prompt +
    '{\\n  "label":' (+ ' ') gives the same first tokens as greedy generation (argmax at the label position). Cost is
    prefill only (~0.3-0.5 s/window vs ~3 s for the full JSON).

    Returns, per window (input order): {"label": "benign"|"0".."7"|None, "p_label": float|None, "resolved": bool}.
    resolved=False means the argmax token was not a label token (caller should fall back to full generation).
    use_prefix_cache=True (default) reuses the KV of the fixed instruction block. Compared with a batch-of-1 no-prefix
    reference on 136 live windows: 0-1 label flips (one borderline window), mean |p| difference <0.01. Fastest mode is
    max_rows=1 (no padding at all): ~0.35 s/window."""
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
    """Compact record for a window the model labels benign: same result shape as classify_windows_batch, but without generating
    the model's free-text explanation, which for benign windows is only a generic sentence. Roles null, every shown tx
    'normal'."""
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
    """Label first, report together: every window gets its label from one prefill pass; only windows labelled non-benign (or
    unresolved) get the full JSON generation (classify_windows_batch). Benign windows get the compact record from
    _synth_benign_result. Same result shape/order as classify_windows_batch."""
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
    """Classifies a SINGLE window, without retrieved context: batch of one."""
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
    """Classifies a SINGLE window WITH a given context block in the prompt, mirroring build_templated_prompt() of
    evaluate_model.py (same header text, same sanitize_rag_text() redaction). The choice between this result and the bare
    one is made by the caller (verdict_rules.gate_rag_with_bare).

    Args:
        window: raw window dict, same shape classify_window() expects.
        rag_context_block: str, the context text to prepend. Hash redaction is applied HERE, not by the caller.
        rag_tier: optional int (1/2/3), used only for the header text shown to the model
            ("--- RETRIEVED CONTEXT (Tier N) ---").
        live_mode: defaults to True here (unlike classify_window()), for windows without a known label. Pass False for
            labelled windows.

    Returns:
        dict, same shape as classify_window()'s return value."""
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
    # Quick check of the single and batched paths:
    # `python agent/classify_tool.py <adapter_dir> <test_file.json> [window_index]`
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

    print("\nQuick check complete -- compare the single-window result above against "
          "batch position 0's result; they should match exactly (same window, same "
          "prompt, same greedy decode -- batching must not change the answer).")