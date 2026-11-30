"""
class_weights.py
==================
Computes INVERSE-SQRT-FREQUENCY class weights for two distinct imbalances
in this project's data, per the project decision log:

  1. WINDOW-LEVEL label imbalance -- even after downsample.py's stratified
     reduction of Label 1, real train counts remain imbalanced (Label 1
     at ~5,251 vs Label 5 at ~309 -- roughly 17x). Rather than downsample
     further (found to cost too much real Label 1 data for too small a
     ratio improvement -- see project discussion), this is corrected via
     loss weighting instead.

  2. tx_roles TAG-LEVEL imbalance -- WITHIN almost every window, "normal"
     heavily dominates the attacker/victim/profit/oracle tags (most
     transactions in any window are background noise, by design). This
     is a SEPARATE imbalance from (1) and needs its own weighting,
     computed at the tag level, not the window level.

WHY INVERSE-SQRT, NOT PLAIN INVERSE FREQUENCY:
  Plain inverse frequency on the real label distribution produces a
  17x weight ratio (rarest class vs most common) -- aggressive enough,
  combined with LoRA's limited adapter capacity and relatively few
  gradient steps versus full fine-tuning, to risk destabilizing training
  on the COMMON classes for the sake of the rare ones. Inverse-sqrt
  compresses this to ~4x, a meaningful correction without that
  volatility risk. This is also the standard default in the imbalanced-
  classification literature for exactly this reason.

WEIGHTS ARE COMPUTED FROM REAL DATA, NOT HARDCODED:
  Both weighting schemes are derived by scanning the actual training
  file at runtime (see compute_label_weights / compute_tx_role_weights
  below) -- never hardcoded guessed numbers, so they stay correct if the
  underlying data changes (e.g. after any future re-balancing).

===============================================================================
FIX 1 (this cycle): compute_label_weights() now calls normalize_label() on
every raw label BEFORE counting, exactly matching what
tokenize_mask_and_weight() (data_collator.py) does when it LOOKS UP a
window's weight at training time via normalize_label(window["label"]).

Why this matters: BEFORE this fix, compute_label_weights() counted
w.get("label") RAW -- no normalization. If the raw label field was ever
stored inconsistently across the pipeline (e.g. "benign" vs "Benign" vs
" benign", or a numeric label stored as a string "3" instead of int 3
somewhere upstream), this would silently create SEPARATE dict keys for
what should be the same logical class. Since the LOOKUP at training time
always goes through normalize_label() and therefore always asks for the
single canonical key (e.g. "benign", or int 3), a raw/un-normalized
weights dict could easily have computed a weight under a DIFFERENT key
than the one ever looked up -- meaning label_weights.get(label_value, 1.0)
would silently fall back to the neutral weight 1.0 for that class, with
NO exception raised anywhere. This is a genuinely dangerous silent-failure
shape: training proceeds normally, nothing crashes, and the model simply
never receives the intended class-imbalance correction for whichever
label(s) happened to hit this mismatch -- which looks exactly like "the
weighting isn't strong enough" rather than "the weighting silently isn't
applied," and is a very plausible contributor to this project's two
previous collapsed runs.

Fix is a single import + one line change (see compute_label_weights below).
This guarantees the weight-computation key space and the weight-lookup
key space can never diverge, regardless of any casing/type inconsistency
upstream in the raw data.
===============================================================================
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import math
from collections import Counter
from typing import Optional

from target_format import normalize_label


def _inverse_sqrt_weights(counts: dict, power: float = 0.5) -> dict:
    """Given {class: count}, returns {class: weight} using
    INVERSE-FREQUENCY-TO-THE-POWER-OF-`power`, normalized so the MEAN
    weight across classes is 1.0 (so total loss magnitude stays roughly
    comparable to an unweighted loss, rather than uniformly scaling
    everything up or down).

    power=0.5 (the ORIGINAL default, kept for backward compatibility)
      -> inverse-SQRT frequency, the gentler correction this project
      started with (compresses a 17x raw imbalance ratio down to ~4x).

    power=1.0 -> full inverse frequency (the raw 17x ratio, uncompressed).

    HISTORY (see project decision log / handoff brief for full detail):
    Run 1 used power=0.5 and collapsed to majority-class prediction
    (Label 1, ~29% of train) with 0% recall elsewhere, despite a
    seemingly converged val loss. Run 2 tried power=1.0 (the more
    aggressive, uncompressed correction) and made things WORSE --
    total collapse to one fixed degenerate output regardless of input.
    Neither weighting strength alone fixed majority-class collapse,
    which is why (per Fix 2 in data_collator.py / full_scale_train.py
    this cycle) the token-level DILUTION of the label weight's
    influence within each example's total scored-token budget is now
    also being addressed directly, rather than continuing to treat
    `power` as the only lever. Current plan: revert to power=0.5 on
    the newly re-split, re-downsampled data (final_merged_splits_v2),
    now WITH the dilution fix and the weight-key fix (this file)
    active, before considering touching `power` again.
    """
    n_classes = len(counts)
    total = sum(counts.values())
    if total == 0 or n_classes == 0:
        return {c: 1.0 for c in counts}

    raw = {c: (total / (n_classes * n)) ** power if n > 0 else 0.0 for c, n in counts.items()}
    mean_raw = sum(raw.values()) / n_classes if n_classes else 1.0
    if mean_raw == 0:
        return {c: 1.0 for c in counts}
    return {c: w / mean_raw for c, w in raw.items()}


def compute_label_weights(windows: list, power: float = 0.5) -> dict:
    """Scans a list of raw window dicts and returns {label_value: weight}
    (label_value as returned by normalize_label() -- int 0-7 or the
    canonical string "benign") using inverse-frequency-to-the-power-of-
    `power`.

    FIX 1: labels are normalized via normalize_label() BEFORE counting,
    so this function's key space is GUARANTEED to match the key space
    used at lookup time (tokenize_mask_and_weight() in data_collator.py
    also calls normalize_label(window["label"]) before doing
    label_weights.get(...)). See module docstring above for the full
    rationale -- this was previously a silent gap, now closed.

    Returns weights keyed by the NORMALIZED label value, so callers must
    look up via normalize_label(window["label"]), not window["label"]
    directly (this is already what data_collator.py does).
    """
    counts = Counter(normalize_label(w.get("label")) for w in windows)
    return _inverse_sqrt_weights(dict(counts), power=power)


def parse_label_weight_boost(spec: str):
    """Parse 'LABEL:MULT' into (normalized_label, float_multiplier).

    LABEL is 0-7 or benign (any benign casing). MULT must be > 0.
    """
    if ":" not in spec:
        raise ValueError(
            f"Invalid --label-weight-boost {spec!r}; expected LABEL:MULT "
            f"(e.g. '0:1.75' or 'benign:0.9')"
        )
    label_raw, mult_raw = spec.split(":", 1)
    label_raw = label_raw.strip()
    try:
        mult = float(mult_raw.strip())
    except ValueError as e:
        raise ValueError(
            f"Invalid multiplier in --label-weight-boost {spec!r}: {mult_raw!r}"
        ) from e
    if mult <= 0:
        raise ValueError(
            f"Label weight boost multiplier must be > 0, got {mult} in {spec!r}"
        )
    if label_raw.lower() == "benign":
        label = "benign"
    else:
        try:
            label = int(label_raw)
        except ValueError as e:
            raise ValueError(
                f"Invalid label in --label-weight-boost {spec!r}; "
                f"expected 0-7 or 'benign'"
            ) from e
        if label not in range(8):
            raise ValueError(
                f"Invalid label {label} in --label-weight-boost {spec!r}; "
                f"expected 0-7 or 'benign'"
            )
    return label, mult


def apply_label_weight_boosts(label_weights: dict, boosts: Optional[dict]) -> dict:
    """Apply error-driven per-label multipliers ON TOP of inverse-freq weights.

    IMPORTANT (do-not-harm-others): multipliers are applied in place to the
    named labels only. Other labels keep their exact prior weights. We do
    NOT re-mean-normalize afterward (that would slightly downweight every
    other class to pay for the boost).

    boosts: {normalized_label: multiplier}, e.g. {0: 1.75}. None/empty = no-op.
    """
    if not boosts:
        return dict(label_weights)
    out = dict(label_weights)
    for label, mult in boosts.items():
        if label not in out:
            raise KeyError(
                f"Cannot boost label {label!r}: not present in computed "
                f"label_weights keys {sorted(out.keys(), key=str)}. "
                f"Check that this label exists in the train file."
            )
        if mult <= 0:
            raise ValueError(f"Boost multiplier for {label!r} must be > 0, got {mult}")
        out[label] = out[label] * mult
    return out


VALID_ROLE_TAGS = ["attacker", "victim", "profit", "oracle", "normal"]


def compute_tx_role_weights(windows: list, power: float = 0.5) -> dict:
    """Scans a list of raw window dicts and returns {role_tag: weight}
    (role_tag being one of VALID_ROLE_TAGS) using inverse-frequency-to-
    the-power-of-`power`, computed over EVERY transaction across EVERY
    window (i.e. tag-level counts, not window-level) -- this is
    deliberately a DIFFERENT computation from compute_label_weights,
    since this imbalance exists WITHIN windows (mostly "normal"), not
    just across them.

    Transactions with a missing/None role are treated as "normal" for
    counting purposes, consistent with target_format.py's
    build_tx_roles() fallback.

    NOTE on tags absent from this data slice: some tags (typically
    "oracle"/"profit") only apply to specific labels and may have ZERO
    occurrences in a given slice (e.g. a small sample, or a single
    split). A naive fallback of "treat 0 as 1" would badly DISTORT the
    weights of tags that DO appear with a genuinely small-but-nonzero
    count (e.g. "victim" at 10 occurrences would look LESS rare than a
    fallback-to-1 "oracle" that never appears at all, which is backwards
    -- a tag with a few real occurrences should never be weighted lower
    than a tag with NO occurrences). Fix: compute weights ONLY over tags
    that actually appear (count > 0); any tag with zero occurrences gets
    the MAXIMUM weight among the tags that do appear (a reasonable
    "at least as rare as the rarest observed tag" default, rather than a
    distorting fallback count).

    NOTE: this function's key space (VALID_ROLE_TAGS strings) has no
    normalize_label-style ambiguity risk -- tags are always plain lower-
    case strings by construction (build_tx_roles() in target_format.py
    always emits tx.get("role") or "normal", never any other casing/
    type), so no equivalent Fix-1-style change is needed here.
    """
    counts = Counter()
    for w in windows:
        for tx in w.get("transactions", []):
            role = tx.get("role") or "normal"
            counts[role] += 1

    present_counts = {tag: counts[tag] for tag in VALID_ROLE_TAGS if counts.get(tag, 0) > 0}
    if not present_counts:
        # degenerate case: no transactions at all in this data -- return
        # uniform weights rather than dividing by zero anywhere.
        return {tag: 1.0 for tag in VALID_ROLE_TAGS}

    weights = _inverse_sqrt_weights(present_counts, power=power)
    max_weight = max(weights.values())
    for tag in VALID_ROLE_TAGS:
        if tag not in weights:
            weights[tag] = max_weight
    return weights


def load_and_compute_all_weights(train_file_path: str, power: float = 0.5,
                                  label_weight_boosts: Optional[dict] = None):
    """Convenience entry point: loads a real train window file and
    computes both weighting schemes in one call. Returns
    (label_weights, tx_role_weights).

    power: passed through to BOTH weighting schemes. See
    _inverse_sqrt_weights' docstring -- 0.5 = original gentle default
    (inverse-sqrt), 1.0 = full inverse-frequency (stronger correction).

    label_weight_boosts: optional {label: multiplier} applied AFTER
    inverse-freq via apply_label_weight_boosts() (no re-normalization).
    """
    with open(train_file_path, "r", encoding="utf-8") as f:
        windows = json.load(f)
    label_weights = compute_label_weights(windows, power=power)
    label_weights = apply_label_weight_boosts(label_weights, label_weight_boosts)
    tx_role_weights = compute_tx_role_weights(windows, power=power)
    return label_weights, tx_role_weights


def weight_diagnostics_report(train_file_path: str, power: float = 0.5,
                               label_weight_boosts: Optional[dict] = None) -> dict:
    """NEW (this cycle): builds a full, human-readable diagnostics dict
    describing exactly what weights were computed and why, intended to be
    dumped to disk (JSON) at the START of every real training run -- see
    full_scale_train.py's Step 2. This is deliberately SEPARATE from
    load_and_compute_all_weights() (which stays minimal/fast for the
    actual training hot path) so the diagnostics-gathering itself never
    risks slowing down or complicating the real weight computation.

    Captures, per label and per tx_roles tag:
      - raw count in the real training file (normalized key)
      - computed weight
      - normalized key type (to catch any remaining type-inconsistency
        upstream, defensively, even after Fix 1)

    This file is intended to be inspected BY HAND before committing to a
    multi-hour run, and re-inspected if a run's results look collapsed
    again -- so a human can immediately see "was the intended weight
    actually computed for every label, and does it look sane" without
    re-deriving it from scratch or guessing.
    """
    with open(train_file_path, "r", encoding="utf-8") as f:
        windows = json.load(f)

    raw_label_counts = Counter(w.get("label") for w in windows)
    normalized_label_counts = Counter(normalize_label(w.get("label")) for w in windows)
    label_weights_base = _inverse_sqrt_weights(dict(normalized_label_counts), power=power)
    label_weights = apply_label_weight_boosts(label_weights_base, label_weight_boosts)

    # Defensive check: if raw and normalized counts DISAGREE in total
    # distinct-key count, that's direct evidence the raw data had
    # type/casing inconsistencies that Fix 1 is now correctly collapsing
    # together -- surfaced here explicitly rather than silently fixed
    # with no visibility.
    raw_key_types = sorted({type(k).__name__ for k in raw_label_counts.keys()})
    n_raw_distinct_keys = len(raw_label_counts)
    n_normalized_distinct_keys = len(normalized_label_counts)
    label_key_collapse_detected = n_raw_distinct_keys != n_normalized_distinct_keys

    tx_role_weights = compute_tx_role_weights(windows, power=power)
    tx_role_counts = Counter()
    for w in windows:
        for tx in w.get("transactions", []):
            role = tx.get("role") or "normal"
            tx_role_counts[role] += 1

    report = {
        "train_file": train_file_path,
        "weight_power": power,
        "label_weight_boosts": {
            str(k): v for k, v in sorted((label_weight_boosts or {}).items(), key=lambda kv: str(kv[0]))
        },
        "n_windows": len(windows),
        "label_weighting": {
            "raw_distinct_keys_seen": n_raw_distinct_keys,
            "raw_key_python_types_seen": raw_key_types,
            "normalized_distinct_keys_seen": n_normalized_distinct_keys,
            "label_key_collapse_detected": label_key_collapse_detected,
            "per_label": {
                str(label): {
                    "count": normalized_label_counts[label],
                    "weight_before_boost": label_weights_base[label],
                    "weight": label_weights[label],
                }
                for label in sorted(normalized_label_counts.keys(), key=str)
            },
        },
        "tx_role_weighting": {
            "per_tag": {
                tag: {
                    "count": tx_role_counts.get(tag, 0),
                    "weight": tx_role_weights[tag],
                }
                for tag in VALID_ROLE_TAGS
            },
        },
    }

    if label_key_collapse_detected:
        report["WARNING"] = (
            f"label_key_collapse_detected=True: raw label field had "
            f"{n_raw_distinct_keys} distinct Python key(s) (types: {raw_key_types}) "
            f"but only {n_normalized_distinct_keys} distinct NORMALIZED key(s). "
            f"This means Fix 1 (normalize_label in compute_label_weights) was "
            f"NECESSARY -- without it, this training file's weighting would have "
            f"been silently wrong for at least one label. Investigate the raw "
            f"label field's type/casing consistency in {train_file_path} if this "
            f"is unexpected."
        )

    return report


if __name__ == "__main__":
    # Self-test using a small synthetic population with a KNOWN, hand-
    # checkable imbalance, to verify the math independent of any real file.
    synthetic_windows = (
        [{"label": 1, "transactions": [{"role": "attacker"}, {"role": "normal"}, {"role": "normal"}]}] * 500
        + [{"label": 5, "transactions": [{"role": "victim"}, {"role": "normal"}]}] * 10
        + [{"label": "benign", "transactions": [{"role": "normal"}, {"role": "normal"}, {"role": "normal"}]}] * 100
    )

    print("Label counts:", Counter(w["label"] for w in synthetic_windows))
    label_weights = compute_label_weights(synthetic_windows)
    print("Label weights (inverse-sqrt, mean-normalized to 1.0):")
    for label, weight in sorted(label_weights.items(), key=lambda kv: str(kv[0])):
        print(f"  {label!r}: {weight:.3f}")

    assert label_weights[5] > label_weights[1], "FAIL: rarer label (5) should have a HIGHER weight than common label (1)"
    assert label_weights[1] < 1.0, "FAIL: the most common label should be weighted BELOW the mean (1.0)"
    print("\nLabel weighting check passed: rare class weighted higher, common class weighted lower than mean.")

    # ---- FIX 1 regression test: mixed-casing/whitespace "benign" labels
    # must all collapse into ONE weight key, not be silently split. ----
    print("\n--- FIX 1 regression test: inconsistent benign casing must collapse to one key ---")
    mixed_casing_windows = (
        [{"label": 1, "transactions": [{"role": "normal"}]}] * 100
        + [{"label": "benign", "transactions": [{"role": "normal"}]}] * 5
        + [{"label": "Benign", "transactions": [{"role": "normal"}]}] * 5
        + [{"label": " BENIGN ", "transactions": [{"role": "normal"}]}] * 5
    )
    raw_keys = set(w["label"] for w in mixed_casing_windows)
    print(f"  Raw distinct label values in synthetic data: {raw_keys}")
    assert len(raw_keys) == 4, "Test setup sanity check failed"

    mixed_weights = compute_label_weights(mixed_casing_windows)
    print(f"  Computed weight keys: {list(mixed_weights.keys())}")
    assert "benign" in mixed_weights, "FAIL: normalized 'benign' key should exist"
    assert len(mixed_weights) == 2, (
        f"FAIL: expected exactly 2 normalized classes (1 and 'benign'), got "
        f"{len(mixed_weights)}: {list(mixed_weights.keys())} -- Fix 1 regression!"
    )
    # the 15 mixed-casing benign windows should ALL have been counted
    # together as one class of size 15, not split into three classes of 5 each.
    from target_format import normalize_label as _norm
    benign_count_check = sum(1 for w in mixed_casing_windows if _norm(w["label"]) == "benign")
    assert benign_count_check == 15, f"Test setup sanity check failed: {benign_count_check}"
    print("  PASS: mixed-casing benign labels correctly collapsed into a single weight key.")

    # Simulate what would happen WITHOUT the fix, to make the regression
    # concrete rather than abstract:
    raw_counts_unfixed = Counter(w["label"] for w in mixed_casing_windows)
    print(f"  (For contrast, WITHOUT Fix 1, raw Counter would have produced "
          f"{len(raw_counts_unfixed)} separate keys: {dict(raw_counts_unfixed)} -- "
          f"each would get its OWN, individually-distorted weight, and none of "
          f"them would match the lookup key 'benign' used at training time except "
          f"the one that happened to already be lowercase/unstripped.)")

    role_counts = Counter()
    for w in synthetic_windows:
        for tx in w["transactions"]:
            role_counts[tx["role"]] += 1
    print("\nRole tag counts:", dict(role_counts))
    tx_role_weights = compute_tx_role_weights(synthetic_windows)
    print("tx_roles weights (inverse-sqrt, mean-normalized to 1.0):")
    for tag, weight in sorted(tx_role_weights.items()):
        print(f"  {tag}: {weight:.3f}")

    assert tx_role_weights["normal"] < tx_role_weights["attacker"], (
        "FAIL: 'normal' (dominant tag) should be weighted LOWER than 'attacker' (rare tag)"
    )
    assert tx_role_weights["victim"] > 1.0, "FAIL: rare tag 'victim' should be weighted above the mean"
    print("\ntx_roles weighting check passed: rare tags weighted higher, 'normal' weighted lower than mean.")

    print("\n--- Label-0 boost: multiply only that class, leave others unchanged ---")
    base = compute_label_weights(synthetic_windows)
    boosted = apply_label_weight_boosts(base, {5: 1.75})
    assert abs(boosted[5] - base[5] * 1.75) < 1e-9
    assert abs(boosted[1] - base[1]) < 1e-9
    assert abs(boosted["benign"] - base["benign"]) < 1e-9
    lab, mult = parse_label_weight_boost("0:1.75")
    assert lab == 0 and mult == 1.75
    print("  PASS: boost multiplies target only; parse_label_weight_boost works.")

    print("\nAll class_weights.py self-tests passed (including Fix 1 regression test).")