"""
Phase 1 -> Phase 2 bridge: converts empirical frequencies into normalized
initial weights, for all 8 labels, reading directly from the unified
Phase 1 output (phase1_empirical_frequency_all_labels.json).

REPLACES the old 3-label version, which:
  - only handled displacement/insertion/suppression (hardcoded)
  - read a flat `raw_counts` dict that no longer matches the current
    Phase 1 output shape (`overlay_heuristic_frequencies`, with
    `corrected_frequency_percent` per heuristic, some of which are None)
  - had no concept of N/A heuristics at all -- would have crashed or
    silently miscomputed on any None value

KEY DESIGN DECISIONS:
  1. `overlay_heuristic_frequencies` contains every label's real detection
     heuristics. All eight labels derive initial weights from this single
     scored set.
  2. A heuristic with `corrected_frequency_percent == None` (100% N/A for
     that label -- structurally inapplicable) is EXCLUDED from that
     label's weight computation entirely, not treated as 0. This mirrors
     the same N/A-vs-False principle applied throughout Phase 1.
  3. Weights are normalized to sum to 1.0 ONLY over the applicable
     (non-N/A) heuristics for that label -- a label with fewer applicable
     heuristics still gets weights that sum to 1,
     they're just spread over a smaller heuristic set.
  4. A label whose overlay is unexpectedly empty produces an empty
     weights dict with a clear warning, not a crash.
     Under the current unified design this indicates missing scored
     heuristics and must be investigated before Phase 2.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os

# EDIT to your actual path
PHASE1_RESULTS_PATH = str(__import__('paths').HEURISTICS / "phase1_empirical_frequency_all_labels.json")
OUTPUT_PATH = str(__import__('paths').HEURISTICS / "heuristic_weights_all_labels.json")


def convert_frequencies_to_weights(phase1_results_path=PHASE1_RESULTS_PATH, output_path=OUTPUT_PATH):
    print(f"Loading Phase 1 results from {phase1_results_path} ...")
    with open(phase1_results_path, 'r', encoding='utf-8') as f:
        phase1_data = json.load(f)

    weights = {}

    for label_name, label_result in phase1_data.items():
        print(f"\nProcessing {label_name}...")

        overlay_freqs = label_result.get('overlay_heuristic_frequencies', {})
        total_entries = label_result.get('total_entries_analyzed', 0)
        label_id = label_result.get('label')

        if not overlay_freqs:
            print(f"  WARNING: no scored overlay heuristics for this label. "
                  f"Weights left empty; investigate before running Phase 2.")
            weights[label_name] = {
                'label': label_id,
                'total_entries_analyzed': total_entries,
                'normalized_weights': {},
                'excluded_na_heuristics': [],
                'metadata': {
                    'normalization_method': 'corrected_frequency_sum_excluding_na',
                    'note': 'No scored overlay heuristics found; investigate before Phase 2.',
                },
            }
            continue

        # Separate applicable (non-N/A) from excluded (N/A) heuristics
        applicable = {}
        excluded_na = []

        for heuristic, stats in overlay_freqs.items():
            corrected = stats.get('corrected_frequency_percent')
            if corrected is None:
                excluded_na.append(heuristic)
            else:
                applicable[heuristic] = corrected

        if not applicable:
            print(f"  All overlay heuristics are 100% N/A for this label "
                  f"(legacy tri-state overlay case). Weights left empty -- "
                  f"Phase 2 MC will start from uniform initialization, as planned.")
            weights[label_name] = {
                'label': label_id,
                'total_entries_analyzed': total_entries,
                'normalized_weights': {},
                'excluded_na_heuristics': excluded_na,
                'metadata': {
                    'normalization_method': 'corrected_frequency_sum_excluding_na',
                    'note': 'All overlay heuristics were N/A for this label; use uniform '
                            'initialization in Phase 2.',
                },
            }
            continue

        # Normalize corrected frequencies (already 0-100 scale) to sum to 1.0,
        # computed ONLY over applicable (non-N/A) heuristics.
        total_corrected = sum(applicable.values())

        if total_corrected == 0:
            # Every applicable heuristic came back at a real, computed 0% --
            # genuinely different from N/A (which means "uncomputable"), but
            # still degenerate for normalization purposes (would divide by
            # zero). Fall back to uniform weights across the applicable set.
            print(f"  WARNING: all applicable heuristics have 0% corrected frequency "
                  f"(real zero, not N/A). Falling back to uniform weights across "
                  f"the {len(applicable)} applicable heuristics.")
            normalized_weights = {h: 1.0 / len(applicable) for h in applicable}
        else:
            normalized_weights = {h: freq / total_corrected for h, freq in applicable.items()}

        weights[label_name] = {
            'label': label_id,
            'total_entries_analyzed': total_entries,
            'normalized_weights': normalized_weights,
            'scaled_weights_100x': {h: w * 100 for h, w in normalized_weights.items()},
            'excluded_na_heuristics': excluded_na,
            'total_corrected_frequency_sum': total_corrected,
            'metadata': {
                'normalization_method': 'corrected_frequency_sum_excluding_na',
                'scaling_factor': 100,
                'n_applicable_heuristics': len(applicable),
                'n_excluded_na_heuristics': len(excluded_na),
            },
        }

        print(f"  Total entries analyzed: {total_entries}")
        print(f"  Applicable heuristics: {len(applicable)}  |  Excluded (N/A): {len(excluded_na)}")
        if excluded_na:
            print(f"    Excluded: {excluded_na}")
        print(f"  Normalized weights sum: {sum(normalized_weights.values()):.6f}")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(weights, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"Weights saved to: {output_path}")
    print(f"{'='*70}")

    print("\nSummary by label:")
    for label_name, w in weights.items():
        print(f"\n{label_name.upper()}:")
        print(f"  Total entries analyzed: {w['total_entries_analyzed']}")
        if not w['normalized_weights']:
            print(f"  (WARNING: no applicable scored heuristics; investigate before Phase 2)")
            continue
        print(f"  Applicable heuristics: {w['metadata']['n_applicable_heuristics']}")
        if w['excluded_na_heuristics']:
            print(f"  Excluded (N/A): {w['excluded_na_heuristics']}")
        sorted_h = sorted(w['normalized_weights'].items(), key=lambda x: x[1], reverse=True)
        print(f"  Top heuristics by weight:")
        for h, weight in sorted_h[:5]:
            print(f"    {h}: {weight:.4f} ({weight*100:.2f}%)")

    return weights


if __name__ == "__main__":
    convert_frequencies_to_weights()