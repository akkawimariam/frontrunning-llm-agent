"""Phase 3 driver script: mutual information analysis of the heuristics.

Loads the dataset, builds the CrossLabelCache, loads the Phase 1 frequencies and the validated Phase 2 weights, then runs
mi_analysis.py and mi_dependency_matrix.py and assembles the final report. The default paths follow the repository layout.

Per label:
  - Full-population MI table (every label)
  - Family A secondary MI table (labels 0, 3, 4 only)
  - Within-label pairwise dependency matrix + clustering (every label)
  - Weight-divergence cross-check against phase2_full_report.json
  - Freshness check against phase1_empirical_frequency_all_labels.json
  - Retrieval-ready discriminator sentence

Across all labels:
  - Family A shared-name dependencies (labels 0, 3, 4)
  - Cross-attack-type dependencies (all 8 labels, using the full cross-label cache)

If a required file is missing, or if the Phase 2 result is not fully VALIDATED, the script stops with a clear message."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import sys
import os
import math

# =============================================================================
# PATHS (defaults follow the repository layout)
# =============================================================================
_THIS_DIR = str(__import__('paths').HEURISTICS)
_PHASE1_DIR = str(__import__('paths').HEURISTICS)
_PHASE2_DIR = str(__import__('paths').HEURISTICS)

DATASET_PATH = str(__import__('paths').DATASET / "unified_dataset_all_8_labels.json")
PHASE1_FREQUENCIES_PATH = os.path.join(
    _PHASE1_DIR, "phase1_empirical_frequency_all_labels.json"
)
PHASE2_FULL_REPORT_PATH = os.path.join(
    _PHASE2_DIR, "phase2_full_report.json"
)
OUTPUT_DIR = os.path.join(_THIS_DIR, "phase3_output")

# The modules of Phases 1 and 2 are added to sys.path in main().

# Heuristics of labels 3 and 4 that determine the label by construction (a Phase 2 finding).
TAUTOLOGICAL_HEURISTICS_BY_LABEL = {
    3: ['both_target_nft_contract'],
    4: ['victim_marketplace_membership'],
}

REQUIRED_PHASE2_VERDICT = "VALIDATED -- meets all go/no-go floors"


def extract_phase1_rates_for_label(phase1_data, label, label_name):
    """
    Phase 1 JSON is keyed by label NAME (e.g. "displacement"), with rates
    nested under overlay_heuristic_frequencies[*].corrected_frequency_percent.
    Returns {heuristic_name: corrected_frequency_percent}.
    """
    label_block = (
        phase1_data.get(label_name)
        or phase1_data.get(str(label))
        or phase1_data.get(label)
        or {}
    )
    nested = label_block.get('overlay_heuristic_frequencies', {})
    if nested:
        return {
            h: stats.get('corrected_frequency_percent')
            for h, stats in nested.items()
            if isinstance(stats, dict)
        }
    # Historical flat shape fallback: {heuristic: rate_pct}
    if label_block and all(
        not isinstance(v, dict) for v in label_block.values()
        if v is not None
    ):
        return dict(label_block)
    return {}


def to_strict_json_safe(value):
    """
    Recursively convert report objects to strict-JSON-safe values:
    - NaN/Inf/-Inf -> None (serialized as null)
    - numpy scalars/arrays -> native Python
    """
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass

    if isinstance(value, dict):
        return {k: to_strict_json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_strict_json_safe(v) for v in value]

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value

    return value


def main():
    sys.path.insert(0, _THIS_DIR)
    sys.path.insert(0, _PHASE2_DIR)
    sys.path.insert(0, _PHASE1_DIR)

    from heuristic_definitions import UnifiedHeuristicChecker
    from weights_core import build_cross_label_cache, ALL_LABELS, LABEL_NAMES

    from mi_analysis import (
        collect_heuristic_names, full_population_mi, family_a_secondary_mi,
        check_weight_divergence, freshness_check,
        generate_discriminator_sentence, FAMILY_A,
    )
    from mi_dependency_matrix import (
        within_label_dependency_matrix, family_a_shared_name_dependencies,
        cross_attack_type_dependencies,
    )

    print("Loading dataset...")
    with open(DATASET_PATH, 'r') as f:
        entries = json.load(f)
    print(f"  {len(entries):,} entries loaded")

    print("Loading Phase 1 published frequencies...")
    with open(PHASE1_FREQUENCIES_PATH, 'r') as f:
        phase1_data = json.load(f)

    print("Loading Phase 2 validated weights...")
    with open(PHASE2_FULL_REPORT_PATH, 'r') as f:
        phase2_report = json.load(f)

    phase2_summary = phase2_report.get('final_summary', {})
    phase2_verdict = phase2_summary.get('overall_verdict')
    if phase2_verdict != REQUIRED_PHASE2_VERDICT:
        raise ValueError(
            f"Phase 2 report is not validated (overall_verdict="
            f"{phase2_verdict!r}). Refusing to run Phase 3 against an "
            f"unvalidated weight set. Required: {REQUIRED_PHASE2_VERDICT!r}."
        )

    # Canonical current field: weights frozen after robustness-aware
    # refinement. Fall back only for historical reports.
    weights_by_label = phase2_report.get(
        'final_selected_weights_by_label',
        phase2_report.get(
            'best_weights_by_label',
            phase2_report.get('search_result', {}).get(
                'best_weights_by_label', {}
            ),
        ),
    )
    if not weights_by_label:
        raise ValueError(
            "Could not find final selected weights in phase2_full_report.json. "
            "Refusing to proceed with an empty/guessed weight set."
        )
    empty_labels = [
        label for label in ALL_LABELS
        if not weights_by_label.get(str(label), weights_by_label.get(label, {}))
    ]
    if empty_labels:
        raise ValueError(
            f"Phase 2 final weights are empty for label(s) {empty_labels}. "
            "Run the current all-8-label Phase 2 pipeline before Phase 3."
        )

    print("Building cross-label cache (or reuse an existing one if already built)...")
    checker = UnifiedHeuristicChecker()
    cache = build_cross_label_cache(entries, checker)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    full_report = {}

    # Collect every label's heuristic names once, up front -- needed
    # both for the per-label loop below AND for the cross-label
    # analyses (Family A shared-name, cross-attack-type), which need
    # every label's name list simultaneously rather than one at a time.
    heuristic_names_by_label = {label: collect_heuristic_names(cache, label) for label in ALL_LABELS}

    for label in ALL_LABELS:
        print(f"\n{'='*80}\nLABEL {label} ({LABEL_NAMES[label]})\n{'='*80}")

        heuristic_names = heuristic_names_by_label[label]
        label_weights = weights_by_label.get(label, weights_by_label.get(str(label), {}))

        phase1_rates_this_label = extract_phase1_rates_for_label(
            phase1_data, label, LABEL_NAMES[label]
        )
        if not phase1_rates_this_label:
            print(f"  WARNING: no Phase 1 published rates found for label {label} "
                  f"({LABEL_NAMES[label]}) -- freshness check will be skipped. "
                  f"Expected key '{LABEL_NAMES[label]}' with "
                  f"overlay_heuristic_frequencies in {PHASE1_FREQUENCIES_PATH}.")

        # 1. Full-population MI (every label, every heuristic, every metric).
        full_mi = full_population_mi(cache, label, heuristic_names)

        # 2. Family A secondary MI (None for non-Family-A labels)
        family_mi = family_a_secondary_mi(cache, label, heuristic_names)

        # 3. Within-label full pairwise dependency matrix + clustering
        within_label_matrix = within_label_dependency_matrix(cache, label, heuristic_names)

        # 4. Weight-divergence cross-check
        divergence = check_weight_divergence(label, full_mi, label_weights, cache)

        # 5. Freshness check
        freshness = freshness_check(label, heuristic_names, cache, phase1_rates_this_label) \
            if phase1_rates_this_label else {'per_heuristic': {}, 'any_flagged': False,
                                               'note': 'skipped -- no Phase 1 rates found'}

        # 6. Discriminator sentence
        tautological = TAUTOLOGICAL_HEURISTICS_BY_LABEL.get(label, [])
        sentence = generate_discriminator_sentence(
            label, full_mi, family_mi, divergence, tautological
        )

        print(f"  {sentence}")
        if freshness['any_flagged']:
            print(f"  ** FRESHNESS FLAG: one or more heuristics drifted >1pp from "
                  f"Phase 1's published rates -- see full report before trusting "
                  f"this label's MI. **")

        full_report[label] = {
            'label_name': LABEL_NAMES[label],
            'is_family_a': label in FAMILY_A,
            'full_population_mi': full_mi,
            'family_a_secondary_mi': family_mi,
            'within_label_dependency_matrix': within_label_matrix,
            'weight_divergence': divergence,
            'freshness_check': freshness,
            'discriminator_sentence': sentence,
        }

    # -------------------------------------------------------------------
    # CROSS-CUTTING ANALYSES -- computed ONCE across all labels, not per
    # label, since they inherently span multiple labels at once.
    # -------------------------------------------------------------------
    print(f"\n{'='*80}\nCROSS-LABEL ANALYSES (Family A shared-name + cross-attack-type)\n{'='*80}")

    print("Computing Family A shared-name dependencies...")
    family_a_shared = family_a_shared_name_dependencies(cache, family_labels=sorted(FAMILY_A))
    print(f"  {len(family_a_shared['shared_heuristic_names'])} shared heuristic name(s) found across Family A")

    print("Computing cross-attack-type dependencies (full cross-label cache)...")
    cross_attack = cross_attack_type_dependencies(cache, heuristic_names_by_label, labels=ALL_LABELS)
    print(f"  {len(cross_attack['cross_dependencies'])} cross-label heuristic pairs found")

    full_report['_cross_label_analyses'] = {
        'family_a_shared_name_dependencies': family_a_shared,
        'cross_attack_type_dependencies': cross_attack,
    }

    output_path = os.path.join(OUTPUT_DIR, 'phase3_mi_report_unified_8label.json')
    with open(output_path, 'w') as f:
        strict_report = to_strict_json_safe(full_report)
        json.dump(strict_report, f, indent=2, allow_nan=False)
    print(f"\n\nFull report saved: {output_path}")

    return full_report


if __name__ == "__main__":
    main()