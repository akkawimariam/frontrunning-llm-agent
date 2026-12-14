"""class_weights.py
==================
Computes class weights (inverse frequency to the power 0.5 by default) for two distinct imbalances:

  1. WINDOW-LEVEL label imbalance: the training split holds far more windows of the common labels than of the
     rarest one. Corrected through the loss rather than by further down-sampling, which would cost real data.

  2. tx_roles TAG-LEVEL imbalance: WITHIN almost every window, "normal" dominates the
     attacker/victim/profit/oracle tags, as most transactions are background. This needs its own weighting,
     computed at the tag level.

WHY INVERSE-SQRT, NOT PLAIN INVERSE FREQUENCY:
  Plain inverse frequency gives the rarest class a very large weight, which can destabilise training on the
  common classes given the limited capacity of a LoRA adapter. The inverse square root compresses the ratio and
  is a standard choice for imbalanced classification.

WEIGHTS ARE COMPUTED FROM THE DATA, NOT HARDCODED:
  Both schemes are derived from the training file at runtime (compute_label_weights / compute_tx_role_weights).

LABEL NORMALIZATION:
  compute_label_weights() calls normalize_label() on every raw label BEFORE counting, exactly as
  tokenize_mask_and_weight() (data_collator.py) does when it looks up a window's weight. The keys used to compute
  the weights and the keys used to look them up can therefore never differ. Without this, an inconsistent raw label
  ("Benign", " benign", or "3" instead of 3) would silently fall back to the neutral weight 1.0."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import math
from collections import Counter
from typing import Optional

from target_format import normalize_label


def _inverse_sqrt_weights(counts: dict, power: float = 0.5) -> dict:
    """Given {class: count}, returns {class: weight} using INVERSE-FREQUENCY-TO-THE-POWER-OF-`power`, normalized so
    that the MEAN weight across classes is 1.0 (the total loss magnitude stays comparable to an unweighted loss).

    power=0.5 (default, used for the reported model) -> inverse-SQRT frequency, the gentler correction.
    power=1.0 -> full inverse frequency (uncompressed ratio).

    The weight only scales the label term of the loss. Its share of the gradient is set separately by
    --label-loss-alpha (see data_collator.py and loss.py)."""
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
    """Scans a list of raw window dicts and returns {label_value: weight} (label_value as returned by
    normalize_label(): int 0-7 or the string "benign") using inverse-frequency-to-the-power-of-`power`.

    Labels are normalized via normalize_label() BEFORE counting, so the keys match those used at lookup time
    (tokenize_mask_and_weight() in data_collator.py). Callers must look up via normalize_label(window["label"]), not
    window["label"] directly."""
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
    """Scans a list of raw window dicts and returns {role_tag: weight} (role_tag being one of VALID_ROLE_TAGS) using
    inverse-frequency-to-the-power-of-`power`, computed over EVERY transaction of EVERY window (tag-level counts).
    This differs from compute_label_weights because the imbalance exists WITHIN windows (mostly "normal").

    Transactions with a missing/None role count as "normal", consistent with target_format.build_tx_roles().

    Tags absent from the data: some tags (typically "oracle"/"profit") apply only to specific labels and may not occur
    in a given slice. Counting them as 1 would distort the weights of the tags that do occur, so weights are computed
    ONLY over tags with count > 0, and a tag without occurrences gets the MAXIMUM weight among them.

    The keys (VALID_ROLE_TAGS strings) are always plain lower-case strings by construction (build_tx_roles()), so no
    normalization is needed here."""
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
    _inverse_sqrt_weights' docstring -- 0.5 = default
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
    """Builds a human-readable diagnostics dict of the computed weights, written to disk (JSON) at the START of a
    training run (Step 2 of qlora_trainer.py). Kept separate from load_and_compute_all_weights(), which is used in
    training itself.

    Per label and per tx_roles tag:
      - raw count in the training file (normalized key)
      - computed weight
      - normalized key type (to show any type inconsistency in the raw data)

    It is meant to be checked by hand before a long run: was the intended weight computed for every label?"""
    with open(train_file_path, "r", encoding="utf-8") as f:
        windows = json.load(f)

    raw_label_counts = Counter(w.get("label") for w in windows)
    normalized_label_counts = Counter(normalize_label(w.get("label")) for w in windows)
    label_weights_base = _inverse_sqrt_weights(dict(normalized_label_counts), power=power)
    label_weights = apply_label_weight_boosts(label_weights_base, label_weight_boosts)

    # If the raw and the normalized labels have a different number of distinct keys, the raw data contains type or
    # casing inconsistencies that the normalization merges; reported explicitly here.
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
            f"The normalization in compute_label_weights merges "
            f"them; without it, this training file's weighting would have "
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

    # ---- Label normalization: mixed-casing/whitespace "benign" labels must all map to ONE weight key. ----
    print("\n--- Label normalization: inconsistent benign casing must collapse to one key ---")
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
        f"{len(mixed_weights)}: {list(mixed_weights.keys())} -- label normalization failed!"
    )
    # the 15 mixed-casing benign windows should ALL have been counted
    # together as one class of size 15, not split into three classes of 5 each.
    from target_format import normalize_label as _norm
    benign_count_check = sum(1 for w in mixed_casing_windows if _norm(w["label"]) == "benign")
    assert benign_count_check == 15, f"Test setup sanity check failed: {benign_count_check}"
    print("  PASS: mixed-casing benign labels correctly collapsed into a single weight key.")

    # Raw counting without normalization, for contrast:
    raw_counts_unfixed = Counter(w["label"] for w in mixed_casing_windows)
    print(f"  (For contrast, WITHOUT normalization, raw Counter would have produced "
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

    print("\nAll class_weights.py self-tests passed (including label normalization).")