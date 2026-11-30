"""
data_collator.py
=================
Combines prompt_format.py + target_format.py into actual model-ready
training examples: input_ids, attention_mask, and labels (with masking).

Masking rules for the `labels` tensor (per locked decisions):
  1. PROMPT tokens are always masked (-100) -- the model is never trained
     to "predict" the prompt itself, only to generate the target JSON
     that follows it. This is completely standard for causal-LM
     instruction tuning, not specific to this project.
  2. Within the TARGET JSON, the `explanation` field's value tokens are
     ALSO masked (-100) -- per the locked decision that explanation is
     not part of the training loss (see target_format.py docstring).
     `label`, `attacker_tx`, `victim_tx`, `profit_tx`, `oracle_tx`,
     `tx_roles` (added post-decision-log: per-transaction role tagging,
     see target_format.py's build_tx_roles() docstring), plus the JSON
     structural tokens (braces, keys, commas, quotes) all remain
     unmasked and contribute to the loss. tx_roles required NO CHANGE to
     the masking logic below -- target_format.py places it strictly
     AFTER the explanation span, so the existing "mask only inside
     [expl_start, expl_end)" rule already scores it correctly as
     "everything else."

IMPORTANT -- tokenizer requirement:
  This collator relies on the tokenizer's fast (Rust-backed) implementation
  and its `return_offsets_mapping=True` option, which maps each token back
  to the (start, end) character span it came from in the original string.
  This is how we convert the explanation's CHARACTER span (computed in
  target_format.py) into the corresponding TOKEN indices to mask.
  Llama-3.2's tokenizer is a fast tokenizer and supports this -- confirm
  with: `tokenizer.is_fast == True` before relying on this in the real
  run. If for some reason a slow tokenizer is loaded, offsets won't be
  available and this collator will raise an assertion error rather than
  silently mask the wrong tokens.

This module is written to be tested independently of any actual model
loading (see the __main__ self-test), so its logic can be verified before
ever touching the GPU.

===============================================================================
FIX 2 (this cycle) -- LABEL-SPAN WEIGHT DILUTION:

PROBLEM DIAGNOSED: the previous single-`weights`-tensor design applied a
per-token class weight to the label span (typically 1-2 real tokens: a
digit 0-7, or the word "benign") and a per-tag weight to each tx_roles
entry, then combined EVERYTHING into one weighted average loss:

    loss = sum(per_token_loss * per_token_weight) / sum(per_token_weight)

For a window with, say, 20 transactions, the SCORED region contains
roughly 2-5 label tokens against ~150-200 total scored tokens (4 hash
fields + a 20-entry tx_roles dict + JSON structure, all at ~weight 1.0
mean-normalized). This means the label weight -- however large or small
`power` makes it -- only ever touches a small handful of tokens out of
the whole example's loss contribution. Inverse-sqrt (or even full
inverse-frequency) weighting on 2-5 tokens, averaged into a loss
dominated by 150-200 other equal-weight tokens, may simply not move the
gradient enough to prevent majority-class collapse, REGARDLESS of how
aggressive `power` is set -- consistent with this project having tried
BOTH power=0.5 (gentle) and power=1.0 (full) and gotten collapse both
times: the dilution problem sits underneath the `power` knob entirely,
so tuning `power` alone could never fix it.

FIX: the collator now ALSO emits a `label_token_mask` tensor (1.0 for
tokens inside the label's value span, 0.0 everywhere else, including
masked/-100 positions) alongside the existing `weights` tensor. This lets
the trainer (full_scale_train.py) compute label-span loss and
roles-span loss as two SEPARATE, independently-normalized terms, then
combine them with an explicit mixing coefficient
(--label-loss-alpha, default 0.3) -- e.g.:

    loss = alpha * label_loss + (1 - alpha) * roles_loss

This guarantees the label prediction's influence on the gradient has a
GUARANTEED, TUNABLE floor, independent of how many tx_roles entries or
hash-field tokens happen to be in a given window. See
full_scale_train.py's WeightedLossTrainer.compute_loss for the actual
split-and-combine logic; this file's only job is to correctly EMIT the
label_token_mask alongside the existing (renamed, for clarity)
`roles_and_structure_weights` tensor.

The existing per-tag tx_roles weighting (from class_weights.py's
compute_tx_role_weights) is UNCHANGED and still lives inside the
"everything else" term -- Fix 2 does not attempt to also give tx_roles
tags their own guaranteed floor (see Fix 3 discussion in
full_scale_train.py for why this is flagged as a secondary-order
concern, not fixed this cycle).
===============================================================================
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import sys
from prompt_format import format_prompt as format_prompt_role_stripped
from target_format import (
    format_target_with_explanation_span,
    format_target_with_all_spans,
    validate_target_json,
)
from class_weights import VALID_ROLE_TAGS


def build_full_example_text(window, tokenizer, format_prompt_fn=format_prompt_role_stripped,
                             max_normal_transactions=None,
                             max_normal_attack=None, max_normal_benign=None):
    """Returns (full_text, prompt_char_len, explanation_span) for a window:
      - full_text: the FULL chat-templated sequence (system+user turn
        containing the prompt, followed by the assistant turn containing
        the target JSON) -- this is what gets tokenized as one sequence.
      - prompt_char_len: length of everything up to and including the
        assistant-turn-start marker, in characters (used to mask
        everything before the model's own turn out of the loss).
      - explanation_span: (start, end) character indices of the
        explanation VALUE, relative to the FULL text.

    format_prompt_fn: which prompt-formatting function to use. Defaults
    to the standard role-STRIPPED version (prompt_format.py). For the
    A/B dry-run comparison (see project decision log), pass
    prompt_format_role_visible.format_prompt instead to build Version B
    training examples -- everything else in this function (chat
    templating, target/explanation-span handling) stays identical between
    the two; only which fields the model SEES in its input differs.

    IMPORTANT FIX (post dry-run bug): earlier versions of this function
    concatenated prompt + target as plain text with a "\\n" separator.
    This is WRONG for an instruct/chat model like Llama-3.2-3B-Instruct --
    without the model's actual chat template (special tokens marking
    where the user's turn ends and the assistant's turn begins), the
    model has no structural signal for "stop reading input, start
    producing output." The first real dry run confirmed this concretely:
    generation degenerated into continuing the transaction list instead
    of emitting JSON, because nothing marked the input/output boundary.
    Using tokenizer.apply_chat_template() fixes this by using the exact
    special-token structure the model was pretrained to recognize.
    """
    prompt = format_prompt_fn(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    target_json, (expl_start_in_target, expl_end_in_target) = format_target_with_explanation_span(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    # Build the chat-templated prefix (system + user turn, WITHOUT the
    # assistant's response yet) using add_generation_prompt=True -- this
    # appends exactly the tokens that signal "assistant's turn starts now"
    # (e.g. <|start_header_id|>assistant<|end_header_id|>\n\n for Llama-3.x),
    # which is the same thing used at real inference time via .generate().
    messages = [{"role": "user", "content": prompt}]
    prefix_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    full_text = prefix_text + target_json
    prompt_char_len = len(prefix_text)

    expl_start_full = prompt_char_len + expl_start_in_target
    expl_end_full = prompt_char_len + expl_end_in_target

    return full_text, prompt_char_len, (expl_start_full, expl_end_full)


def tokenize_and_mask(window, tokenizer, max_length, format_prompt_fn=format_prompt_role_stripped,
                       max_normal_transactions=None,
                       max_normal_attack=None, max_normal_benign=None):
    """Tokenizes a single window into a training example with proper
    label masking.

    Returns a dict: {"input_ids": [...], "attention_mask": [...], "labels": [...]}
    All three lists are the same length (<= max_length).

    Masking applied to `labels`:
      - all prompt tokens -> -100
      - explanation value tokens (within target) -> -100
      - everything else (target JSON structure + label/role field values) -> real token id

    NEW this cycle: max_normal_transactions is passed straight through to
    build_full_example_text() -- see that function's docstring and
    window_filtering.py's module docstring for the correctness rationale.
    """
    assert tokenizer.is_fast, (
        "This collator requires a FAST tokenizer (supports return_offsets_mapping). "
        f"Got a slow tokenizer ({type(tokenizer)}) -- cannot safely mask the "
        "explanation span at the token level. Load the tokenizer with "
        "use_fast=True (the default for Llama-3.2's tokenizer)."
    )

    full_text, prompt_char_len, (expl_start, expl_end) = build_full_example_text(
        window, tokenizer, format_prompt_fn,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    encoding = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        return_offsets_mapping=True,
    )

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]
    offsets = encoding["offset_mapping"]  # list of (char_start, char_end) per token

    labels = list(input_ids)  # start as a copy, then mask selectively

    full_length_check = len(tokenizer(full_text, truncation=False)["input_ids"])
    truncated = full_length_check > max_length

    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end == 0 and i > 0:
            # special/padding token artifact some tokenizers emit; leave masked defensively
            labels[i] = -100
            continue

        # Rule 1: mask everything that's part of the prompt
        if tok_start < prompt_char_len:
            labels[i] = -100
            continue

        # Rule 2: mask tokens that fall inside the explanation value span
        # A token counts as "inside" if its character range overlaps the
        # explanation span at all (partial overlap at a boundary is masked
        # too, being conservative -- better to mask one extra structural
        # token than to accidentally leave a fragment of explanation text
        # unmasked).
        if tok_start < expl_end and tok_end > expl_start:
            labels[i] = -100
            continue

        # otherwise: this token is part of the scored target (JSON
        # structure, or label/role field values) -- leave it as a real
        # label for the loss.

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "_debug_truncated": truncated,  # informational only, strip before real training if noisy
        "_debug_full_text_len_chars": len(full_text),
        "_debug_full_length_untruncated_tokens": full_length_check,
    }


def tokenize_mask_and_weight(window, tokenizer, max_length, label_weights, tx_role_weights,
                              format_prompt_fn=format_prompt_role_stripped, collect_stats=None,
                              max_normal_transactions=None,
                              max_normal_attack=None, max_normal_benign=None):
    """Like tokenize_and_mask(), but ALSO computes:
      - a per-token `weights` array for tx_roles + structural loss weighting
        (renamed conceptually to "roles_and_structure_weights" -- kept as
        `weights` in the returned dict for backward-compat with any other
        caller, but its role in the loss has narrowed: see Fix 2 above,
        the label span is now handled separately via `label_token_mask`)
      - a per-token `label_token_mask` array (FIX 2): 1.0 for tokens
        strictly inside the label's value span, 0.0 everywhere else
        (including -100/masked positions) -- lets the trainer isolate
        label-span loss as its own term with a guaranteed mixing-
        coefficient floor, instead of being diluted by however many
        tx_roles/hash-field tokens happen to also be in the example.

    Args:
        label_weights: {label_value: weight} from class_weights.compute_label_weights()
            (NOTE: keys are NORMALIZED per Fix 1 -- lookups here use
            normalize_label(window["label"]), matching that.)
        tx_role_weights: {role_tag: weight} from class_weights.compute_tx_role_weights()
        collect_stats: optional dict-like object (e.g. a shared Counter/dict
            passed in by the caller) that this function will mutate in-place
            with running diagnostic counters (FIX 6 -- see full_scale_train.py's
            periodic stats dump). If None, no stats are collected (zero
            overhead in the hot path when not debugging).
        max_normal_transactions: NEW this cycle. If not None, caps the
            number of "normal"/untagged transactions in the window before
            building both the prompt and the target -- see
            window_filtering.py's module docstring for the full rationale.

            CRITICAL BUG THIS FIX CLOSES: this function used to build
            tx_role_by_index directly from window.get("transactions", [])
            -- the RAW, UNFILTERED list. If capping is active, position
            "5" in the RAW list is NOT the same transaction as position
            "5" in the FILTERED list the model actually sees and that
            tx_roles is keyed against. Without this fix, enabling
            max_normal_transactions here would have silently applied the
            WRONG tx_role weight to tokens at each position -- a serious,
            silent training-signal corruption bug. This function now
            builds tx_role_by_index from the SAME filtered transaction
            list (via window_filtering.get_filtered_transactions()) that
            prompt_format.py and target_format.py use, guaranteeing
            consistent indexing throughout.

    Returns a dict: {"input_ids", "attention_mask", "labels", "weights",
    "label_token_mask", ...}
    """
    assert tokenizer.is_fast, (
        "This collator requires a FAST tokenizer (supports return_offsets_mapping). "
        f"Got a slow tokenizer ({type(tokenizer)}) -- cannot safely mask/weight at the "
        "token level. Load the tokenizer with use_fast=True."
    )

    # Reuse the existing, already-verified masking logic entirely.
    base_result = tokenize_and_mask(
        window, tokenizer, max_length, format_prompt_fn,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )

    # Now independently compute label_span / tx_roles_spans using the
    # SAME window and SAME chat-template prefix logic, so character
    # offsets line up with what tokenize_and_mask() already tokenized.
    prompt = format_prompt_fn(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    messages = [{"role": "user", "content": prompt}]
    prefix_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_char_len = len(prefix_text)

    target_json, label_span_in_target, tx_roles_spans_in_target = format_target_with_all_spans(
        window,
        max_normal_transactions=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    label_start_full = prompt_char_len + label_span_in_target[0]
    label_end_full = prompt_char_len + label_span_in_target[1]
    tx_roles_spans_full = {
        idx: (prompt_char_len + s, prompt_char_len + e)
        for idx, (s, e) in tx_roles_spans_in_target.items()
    }

    # sanity check: the full_text tokenize_and_mask() built should match
    # what we just reconstructed here (same prompt_char_len, same target
    # content) -- if this ever drifts (e.g. someone edits
    # build_full_example_text independently of this function), fail loudly
    # rather than silently mis-weighting tokens.
    full_text_check = prefix_text + target_json
    assert full_text_check[label_start_full:label_end_full] == target_json[label_span_in_target[0]:label_span_in_target[1]], (
        "Internal error: label span misaligned between tokenize_and_mask's prefix "
        "and format_target_with_all_spans's target -- weighting would be silently wrong."
    )

    # Look up this window's role weight for its OWN transactions, by
    # position (build_tx_roles uses 1-based index == transaction order).
    #
    # CRITICAL FIX (this cycle): this MUST use the same FILTERED
    # transaction list that prompt_format.py/target_format.py used to
    # build the prompt and tx_roles target -- NOT window.get("transactions",
    # []) directly. If max_normal_transactions capping is active, the RAW
    # list's position "5" is a DIFFERENT transaction than the FILTERED
    # list's position "5" -- using the raw list here would silently apply
    # the WRONG tx_role weight to each token, a serious training-signal
    # corruption bug that would have had NO visible symptom (no exception,
    # no obviously-wrong output) until carefully audited. See
    # window_filtering.py's module docstring for the full rationale this
    # whole feature depends on.
    from window_filtering import get_filtered_transactions
    txs = get_filtered_transactions(
        window,
        max_normal=max_normal_transactions,
        max_normal_attack=max_normal_attack,
        max_normal_benign=max_normal_benign,
    )
    tx_role_by_index = {
        str(i + 1): (tx.get("role") or "normal") for i, tx in enumerate(txs)
    }

    from target_format import normalize_label
    label_value = normalize_label(window["label"])
    this_label_weight = label_weights.get(label_value, 1.0)

    # FIX 6 (debug instrumentation): if this label had to fall back to the
    # neutral weight 1.0 because it's genuinely absent from label_weights
    # (as opposed to legitimately having weight==1.0 by coincidence), flag
    # it -- this is the exact silent-failure shape Fix 1 targeted, so a
    # defensive re-check here costs nothing and catches any FUTURE
    # regression of the same class, not just the one already fixed.
    label_weight_was_fallback = label_value not in label_weights
    if collect_stats is not None:
        collect_stats.setdefault("label_weight_fallback_count", 0)
        collect_stats.setdefault("label_weight_fallback_examples", [])
        if label_weight_was_fallback:
            collect_stats["label_weight_fallback_count"] += 1
            if len(collect_stats["label_weight_fallback_examples"]) < 20:
                collect_stats["label_weight_fallback_examples"].append(
                    {"window_id": window.get("window_id"), "label_value": repr(label_value)}
                )

    encoding = tokenizer(full_text_check, max_length=max_length, truncation=True, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]

    weights = [1.0] * len(offsets)
    label_token_mask = [0.0] * len(offsets)  # FIX 2: separate mask, not folded into weights
    n_label_tokens_found = 0
    n_tx_roles_tokens_found = 0

    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end == 0 and i > 0:
            continue  # matches tokenize_and_mask's special-token handling; weight is moot, already masked

        # FIX 2: label span gets its OWN mask, tracked separately from
        # `weights` -- this token still ALSO gets weights[i] left at 1.0
        # (not this_label_weight) since the label's class-imbalance
        # correction is now applied via the separate label-loss term in
        # the trainer, not by scaling this shared weights tensor. Keeping
        # weights[i]==1.0 here avoids DOUBLE-applying the label weight if
        # a future refactor accidentally sums both terms without care.
        if tok_start < label_end_full and tok_end > label_start_full:
            label_token_mask[i] = 1.0
            n_label_tokens_found += 1
            continue

        # tx_roles weighting: any token overlapping ANY tx_roles entry's span
        matched_tx_roles = False
        for tx_idx, (s, e) in tx_roles_spans_full.items():
            if tok_start < e and tok_end > s:
                role_tag = tx_role_by_index.get(tx_idx, "normal")
                weights[i] = tx_role_weights.get(role_tag, 1.0)
                matched_tx_roles = True
                n_tx_roles_tokens_found += 1
                break
        if matched_tx_roles:
            continue

    # FIX 6: defensive check -- every real (non-degenerate) window should
    # have found AT LEAST ONE label token. Zero found means either the
    # label span computation drifted out of sync with tokenization (a
    # real bug) or truncation cut off the label entirely (shouldn't
    # happen given max_seq_length's documented safety margin, but windows
    # with unusually long calldata/token_transfers content are exactly
    # the kind of edge case worth catching here rather than downstream).
    if n_label_tokens_found == 0:
        msg = (
            f"WARNING: zero label tokens found for window_id={window.get('window_id')} "
            f"(label_value={label_value!r}) -- this example will contribute NOTHING "
            f"to the label-loss term. Likely cause: truncation cut off the label span "
            f"(check _debug_truncated), or a span-alignment bug. This window's label "
            f"weighting is effectively silently void for this example."
        )
        print(msg, file=sys.stderr)
        if collect_stats is not None:
            collect_stats.setdefault("zero_label_tokens_found_count", 0)
            collect_stats["zero_label_tokens_found_count"] += 1
            collect_stats.setdefault("zero_label_tokens_found_examples", [])
            if len(collect_stats["zero_label_tokens_found_examples"]) < 20:
                collect_stats["zero_label_tokens_found_examples"].append(window.get("window_id"))

    result = dict(base_result)
    result["weights"] = weights
    result["label_token_mask"] = label_token_mask
    result["_debug_n_label_tokens_found"] = n_label_tokens_found
    result["_debug_n_tx_roles_tokens_found"] = n_tx_roles_tokens_found
    result["_debug_label_weight_applied"] = this_label_weight
    result["_debug_label_weight_was_fallback"] = label_weight_was_fallback
    return result


class WeightedWindowDataCollator:
    """Like WindowDataCollator, but also produces a `weights` tensor and
    (FIX 2) a `label_token_mask` tensor alongside input_ids/attention_mask/
    labels, using tokenize_mask_and_weight(). Requires label_weights and
    tx_role_weights to be precomputed once (e.g. via
    class_weights.load_and_compute_all_weights() on the real training
    file) and passed in at construction -- NOT recomputed per-batch,
    since that would be wasteful and would also make weights
    inconsistent across batches if computed on a per-batch subset
    instead of the full training distribution.

    FIX 5 (this cycle): accepts an optional `stats` dict (shared, mutable)
    that gets passed through to every tokenize_mask_and_weight() call, so
    a caller (full_scale_train.py) can inspect running diagnostic counters
    (e.g. how many examples hit a label-weight fallback, how many had zero
    label tokens found) DURING training without needing to re-scan
    anything after the fact.
    """

    def __init__(self, tokenizer, max_length, label_weights, tx_role_weights,
                 format_prompt_fn=format_prompt_role_stripped, stats=None,
                 max_normal_transactions=None,
                 max_normal_attack=None, max_normal_benign=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_weights = label_weights
        self.tx_role_weights = tx_role_weights
        self.format_prompt_fn = format_prompt_fn
        self.stats = stats if stats is not None else {}
        self.max_normal_transactions = max_normal_transactions
        self.max_normal_attack = max_normal_attack
        self.max_normal_benign = max_normal_benign
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, batch_windows):
        import torch

        examples = [
            tokenize_mask_and_weight(
                w, self.tokenizer, self.max_length,
                self.label_weights, self.tx_role_weights, self.format_prompt_fn,
                collect_stats=self.stats,
                max_normal_transactions=self.max_normal_transactions,
                max_normal_attack=self.max_normal_attack,
                max_normal_benign=self.max_normal_benign,
            )
            for w in batch_windows
        ]

        max_len_in_batch = max(len(ex["input_ids"]) for ex in examples)
        pad_id = self.tokenizer.pad_token_id

        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []
        weights_batch = []
        label_token_mask_batch = []

        # LEFT-PADDING (changed from right-padding -- see rationale below).
        #
        # WHY THIS CHANGED: full_scale_train.py's WeightedLossTrainer uses
        # `logits_to_keep` to only compute logits for the SCORED (trailing)
        # region of each sequence, which is REQUIRED (not optional) to fit
        # on this project's GPU at real sequence lengths -- confirmed via
        # test_logits_to_keep_fix.py. For batch_size=1, this worked
        # regardless of padding side (no padding needed with exactly one
        # example). But enabling batch_size > 1 (needed for real training
        # speed -- batch_size=1 left the GPU at ~6/20GB utilized with a
        # ~43-hour ETA on this project's real dataset size) requires every
        # example's SCORED region to end at the SAME absolute final
        # position across the batch, so a single logits_to_keep value
        # (applied uniformly to the whole batch) correctly captures every
        # example's real scored content. With right-padding (the previous
        # behavior), padding is appended AFTER each example's real content,
        # so shorter examples' scored regions would NOT align with longer
        # examples' scored regions at the sequence's tail -- breaking the
        # single-logits_to_keep-value approach. Left-padding (padding
        # BEFORE the real content) fixes this: every example's real
        # content, including its scored suffix, ends at the exact same
        # final index regardless of that example's original length.
        #
        # This is also the standard, commonly-recommended padding side for
        # decoder-only/causal-LM architectures in general (independent of
        # this specific logits_to_keep concern), since it keeps the
        # "next token to predict" always at the same relative position
        # from the sequence's end.
        #
        # FIX 2: label_token_mask is padded IDENTICALLY (left-padded with
        # 0.0, meaning "not a label token") -- so it stays aligned with
        # labels/weights/input_ids under the same logits_to_keep tail-slice
        # the trainer applies to everything else.
        for ex in examples:
            pad_len = max_len_in_batch - len(ex["input_ids"])
            input_ids_batch.append([pad_id] * pad_len + ex["input_ids"])
            attention_mask_batch.append([0] * pad_len + ex["attention_mask"])
            labels_batch.append([-100] * pad_len + ex["labels"])
            weights_batch.append([1.0] * pad_len + ex["weights"])
            label_token_mask_batch.append([0.0] * pad_len + ex["label_token_mask"])

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
            "weights": torch.tensor(weights_batch, dtype=torch.float),
            "label_token_mask": torch.tensor(label_token_mask_batch, dtype=torch.float),
        }


class WindowDataCollator:
    """Callable collator class for use with a HuggingFace Trainer /
    DataLoader. Takes a list of raw window dicts and a tokenizer, produces
    a padded batch dict of torch tensors.

    NOTE: torch import is done lazily inside __call__ so this module can
    still be imported and its pure-Python logic (tokenize_and_mask, etc.)
    tested in an environment without torch installed (e.g. for a CPU-only
    sanity check before ever touching the GPU machine).
    """

    def __init__(self, tokenizer, max_length, format_prompt_fn=format_prompt_role_stripped):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.format_prompt_fn = format_prompt_fn
        if self.tokenizer.pad_token is None:
            # Llama tokenizers commonly lack a pad token by default;
            # reuse eos_token as pad -- standard practice, but flagged
            # here explicitly rather than silently assumed.
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, batch_windows):
        import torch  # lazy import -- see class docstring

        examples = [
            tokenize_and_mask(w, self.tokenizer, self.max_length, self.format_prompt_fn)
            for w in batch_windows
        ]

        max_len_in_batch = max(len(ex["input_ids"]) for ex in examples)
        pad_id = self.tokenizer.pad_token_id

        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []

        for ex in examples:
            pad_len = max_len_in_batch - len(ex["input_ids"])
            input_ids_batch.append(ex["input_ids"] + [pad_id] * pad_len)
            attention_mask_batch.append(ex["attention_mask"] + [0] * pad_len)
            labels_batch.append(ex["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
        }


if __name__ == "__main__":
    # ---- Self-test using a MOCK fast-tokenizer-like object ----
    # We can't load the real Llama tokenizer in this sandbox (no network
    # access to huggingface.co), so this test uses a minimal stand-in that
    # implements just enough of the fast-tokenizer interface (character-
    # level "tokens" with offset_mapping) to verify the MASKING LOGIC is
    # correct. This does NOT test real Llama BPE tokenization -- that
    # must be verified on the actual training machine (see the assertion
    # at the top of this file requiring tokenizer.is_fast, and the
    # dry_run_train.py script's own tokenizer smoke-test).

    class MockFastTokenizer:
        """Character-level mock tokenizer: each character is its own
        'token'. Good enough to verify offset-based masking logic without
        needing a real BPE tokenizer or network access."""
        is_fast = True
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "<eos>"

        def __call__(self, text, max_length=None, truncation=False, return_offsets_mapping=False):
            ids = [ord(c) % 1000 + 1 for c in text]  # dummy ids, never 0 (reserved for pad)
            offsets = [(i, i + 1) for i in range(len(text))]
            if truncation and max_length is not None:
                ids = ids[:max_length]
                offsets = offsets[:max_length]
            result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
            if return_offsets_mapping:
                result["offset_mapping"] = offsets
            return result

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            # Minimal stand-in for a real chat template: wraps the user
            # content with clear turn markers, mimicking (in spirit, not
            # exact tokens) what Llama-3.2's real template does -- enough
            # to test that masking correctly covers "everything up to and
            # including the assistant-turn-start marker".
            user_content = messages[0]["content"]
            prefix = f"<|user|>\n{user_content}\n<|assistant|>\n"
            return prefix

    mock_tok = MockFastTokenizer()

    test_window = {
        "window_id": "test1",
        "label": 0,
        "roles": {"attacker_tx": "0xAAA", "victim_tx": "0xBBB", "profit_tx": None, "oracle_tx": None},
        "transactions": [
            {
                "hash": "0xAAA", "from": "0x1", "to": "0x2", "gasPrice": 50000000000,
                "timestamp": 123, "blockNumber": 100, "transactionIndex": 1,
                "input": "0xb61d27f6" + "0" * 20, "nonce": 5, "value": 0,
                "status": 1, "gas": 300000, "gasUsed": 176544,
                "token_transfers": [], "role": "attacker",
            },
            {
                "hash": "0xNORMAL1", "from": "0x9", "to": "0x8", "gasPrice": 10000000000,
                "timestamp": 124, "blockNumber": 100, "transactionIndex": 2,
                "input": "0x", "nonce": 1, "value": 0,
                "status": 1, "gas": 21000, "gasUsed": 21000,
                "token_transfers": [], "role": "normal",
            },
        ],
    }

    print("Building full example text...")
    full_text, prompt_char_len, (expl_start, expl_end) = build_full_example_text(test_window, mock_tok)
    print(f"  prompt_char_len={prompt_char_len}")
    print(f"  explanation span (chars, in full_text)=({expl_start},{expl_end})")
    print(f"  explanation text at that span: {full_text[expl_start:expl_end]!r}")

    print("\nTokenizing and masking (using mock character-level tokenizer)...")
    example = tokenize_and_mask(test_window, mock_tok, max_length=100000)

    n_total = len(example["input_ids"])
    n_masked = sum(1 for l in example["labels"] if l == -100)
    n_unmasked = n_total - n_masked
    print(f"  total tokens={n_total}  masked(-100)={n_masked}  unmasked(scored)={n_unmasked}")

    # Reconstruct the unmasked characters to confirm they correspond to
    # target JSON structure + label/role fields, NOT prompt or explanation
    unmasked_chars = "".join(
        full_text[i] for i, l in enumerate(example["labels"]) if l != -100
    )
    print(f"\n  Reconstructed UNMASKED text (should be target JSON minus explanation value):")
    print(f"  {unmasked_chars!r}")

    assert "attacker_tx" in unmasked_chars, "FAIL: attacker_tx key should be unmasked"
    assert "0xAAA" in unmasked_chars, "FAIL: attacker_tx VALUE should be unmasked"
    assert "0xBBB" in unmasked_chars, "FAIL: victim_tx VALUE should be unmasked"
    assert "This window matches" not in unmasked_chars, "FAIL: explanation text leaked into unmasked/scored region!"
    assert "Transaction 1" not in unmasked_chars, "FAIL: prompt content leaked into unmasked/scored region!"
    assert "You are a blockchain" not in unmasked_chars, "FAIL: system instructions leaked into unmasked/scored region!"
    assert "<|user|>" not in unmasked_chars, "FAIL: chat template user marker leaked into unmasked/scored region!"
    assert "<|assistant|>" not in unmasked_chars, "FAIL: chat template assistant marker leaked into unmasked/scored region!"

    # tx_roles-specific checks: added post-decision-log, verifying that
    # NO collator code changes were needed for it to be correctly scored
    # (target_format.py places tx_roles strictly after the explanation
    # span, so the existing masking rule already handles it as "not
    # prompt, not explanation" = scored).
    assert "tx_roles" in unmasked_chars, "FAIL: tx_roles key should be unmasked (scored)"
    assert '"1": "attacker"' in unmasked_chars, "FAIL: tx_roles entry for transaction 1 (attacker) should be unmasked"
    assert '"2": "normal"' in unmasked_chars, "FAIL: tx_roles entry for transaction 2 (normal) should be unmasked"

    print("\nAll checks passed:")
    print("  - prompt tokens correctly masked")
    print("  - explanation value tokens correctly masked")
    print("  - tx_roles correctly UNMASKED and scored (no collator changes were needed)")
    print("  - label/role field tokens (the actual answer) correctly UNMASKED and scored")

    print("\n" + "=" * 70)
    print("Testing tokenize_mask_and_weight() -- class-weighted loss support")
    print("=" * 70)

    from class_weights import compute_label_weights, compute_tx_role_weights

    # Build a tiny synthetic population to derive DELIBERATELY UNEVEN
    # weights, so we can verify the rare class/tag actually gets a HIGHER
    # weight applied to its tokens in a real tokenize_mask_and_weight() call.
    weighting_population = (
        [{"label": 0, "transactions": [{"role": "normal"}] * 3}] * 20  # common label
        + [{"label": 3, "transactions": [{"role": "normal"}] * 3}] * 1  # rare label
    )
    label_weights = compute_label_weights(weighting_population)
    tx_role_weights = compute_tx_role_weights(weighting_population)
    print(f"Computed label_weights: {label_weights}")
    print(f"Computed tx_role_weights: {tx_role_weights}")

    test_stats = {}
    weighted_example = tokenize_mask_and_weight(
        test_window, mock_tok, max_length=100000,
        label_weights=label_weights, tx_role_weights=tx_role_weights,
        collect_stats=test_stats,
    )

    print(f"\nDebug fields on weighted_example:")
    print(f"  _debug_n_label_tokens_found: {weighted_example['_debug_n_label_tokens_found']}")
    print(f"  _debug_n_tx_roles_tokens_found: {weighted_example['_debug_n_tx_roles_tokens_found']}")
    print(f"  _debug_label_weight_applied: {weighted_example['_debug_label_weight_applied']}")
    print(f"  _debug_label_weight_was_fallback: {weighted_example['_debug_label_weight_was_fallback']}")
    print(f"  collect_stats after call: {test_stats}")

    assert weighted_example["_debug_n_label_tokens_found"] > 0, (
        "FAIL: expected at least one label token to be found for a normal window"
    )
    assert not weighted_example["_debug_label_weight_was_fallback"], (
        "FAIL: label 0 was in label_weights, should not have been a fallback"
    )

    # FIX 2 checks: label_token_mask must be its OWN tensor, non-overlapping
    # with where weights[i] != 1.0 (tx_roles positions) -- these are two
    # DIFFERENT spans by construction (label span vs tx_roles span).
    n_label_mask_set = sum(1 for m in weighted_example["label_token_mask"] if m > 0.5)
    print(f"\n  n_label_mask_set (label_token_mask == 1.0 count): {n_label_mask_set}")
    assert n_label_mask_set == weighted_example["_debug_n_label_tokens_found"], (
        "FAIL: label_token_mask count should match _debug_n_label_tokens_found exactly"
    )
    assert n_label_mask_set > 0, "FAIL: expected some label_token_mask entries to be set"

    # Reconstruct which characters got label_token_mask==1.0, confirm it's
    # ONLY the label value, never prompt/explanation/tx_roles/hash fields.
    full_text_for_check, _, _ = build_full_example_text(test_window, mock_tok)
    label_masked_chars = "".join(
        full_text_for_check[i] for i, m in enumerate(weighted_example["label_token_mask"]) if m > 0.5
    )
    print(f"  Reconstructed label_token_mask-covered text: {label_masked_chars!r}")
    assert "0xAAA" not in label_masked_chars, "FAIL: label_token_mask should not cover attacker_tx value"
    assert "attacker_tx" not in label_masked_chars, "FAIL: label_token_mask should not cover attacker_tx key"
    assert "tx_roles" not in label_masked_chars, "FAIL: label_token_mask should not cover tx_roles"
    print("  PASS: label_token_mask correctly isolates ONLY the label value span, "
          "distinct from tx_roles/hash-field spans (which stay in the `weights` tensor).")

    n_weight_gt1 = sum(1 for w in weighted_example["weights"] if w > 1.0001)
    n_weight_lt1 = sum(1 for w in weighted_example["weights"] if w < 0.9999)
    n_weight_eq1 = len(weighted_example["weights"]) - n_weight_gt1 - n_weight_lt1
    print(f"\nWeight distribution across {len(weighted_example['weights'])} tokens: "
          f">1.0: {n_weight_gt1}  <1.0: {n_weight_lt1}  ==1.0: {n_weight_eq1}")

    print("\nAll tokenize_mask_and_weight() checks:")
    # NOTE (FIX 2 changes this assertion's meaning): the label span itself
    # no longer carries a non-1.0 weight in the `weights` tensor -- it's
    # tracked via label_token_mask instead, and weights[i] is deliberately
    # left at 1.0 there to avoid double-application (see design note in
    # tokenize_mask_and_weight's docstring). So this test population (which
    # only varies LABEL weights, not tx_role weights) should show ALL
    # weights==1.0 in the `weights` tensor now -- the interesting signal
    # moved to label_token_mask + _debug_label_weight_applied instead.
    print(f"  _debug_label_weight_applied = {weighted_example['_debug_label_weight_applied']:.3f} "
          f"(this is what the trainer will use to scale the label-loss TERM, "
          f"not applied inside the shared `weights` tensor anymore -- see Fix 2)")

    # Reconstruct which characters got a non-1.0 weight in `weights`
    # (should now ONLY be tx_roles-driven, never label, never prompt/explanation).
    weighted_chars = "".join(
        full_text_for_check[i] for i, w in enumerate(weighted_example["weights"])
        if w > 1.0001 or w < 0.9999
    )
    assert "You are a blockchain" not in weighted_chars, "FAIL: prompt text should never be non-1.0 weighted"
    assert "Transaction 1" not in weighted_chars, "FAIL: prompt text should never be non-1.0 weighted"
    print("  - no prompt content received a non-1.0 weight (weighting confined to tx_roles spans)")

    print("\nAll class-weighting + Fix 2 (label_token_mask) checks passed.")