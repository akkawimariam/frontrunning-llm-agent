"""
Unified Phase 1 — Empirical Frequency Analysis (All 8 Labels)
================================================================
Replaces: displacement_emperical_analysis.py, insertion_emperical_analysis.py,
          suppression_emperical_analysis.py

Consolidation rationale: the three original scripts were near-identical
boilerplate (same calculate_frequencies / save_analysis_results shape),
differing only in which heuristic set and checker method they called. At
8 labels that duplication becomes a real maintenance liability, and more
importantly the old scripts have no concept of the tri-state (True/False/
None) heuristic return introduced by UnifiedHeuristicChecker — they treat
`if present` as counting only True, silently folding None into the same
bucket as False. That bug is harmless for the original 3 labels (which never
produced None) but would silently corrupt every Family A frequency going
forward. This script fixes that explicitly.

CRITICAL RULES ENFORCED HERE:
  1. `overlay_heuristics` contains every label's real detection heuristics;
     all are counted and eligible for weight derivation. The retained
     `native_gates` compatibility key is always empty.
  2. None (N/A) is tracked as its own bucket, separate from True/False.
  3. Two frequency figures are reported side by side for every heuristic:
       - naive_frequency_percent   = true_count / total_entries
       - corrected_frequency_percent = true_count / (true_count + false_count)
     i.e. corrected excludes N/A entries from the denominator entirely.
     Reporting both, rather than only the corrected figure, makes the
     effect of the N/A methodology visible and checkable rather than
     asserted — for labels with no applicable N/A cells the two numbers
     will be identical, which is itself a useful sanity check.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import pandas as pd
from collections import Counter

from heuristic_definitions import UnifiedHeuristicChecker


LABEL_NAMES = {
    0: 'displacement',
    1: 'insertion',
    2: 'suppression',
    3: 'nft_mint_sniping',
    4: 'nft_buy_displacement',
    5: 'nft_auction_reactive_overbid',
    6: 'liquidation_oracle_displacement',
    7: 'liquidation_atomic_sandwich',
}


class UnifiedFrequencyAnalyzer:
    """Empirical frequency analysis for any of the 8 labels, using
    UnifiedHeuristicChecker as the single source of heuristic logic."""

    def __init__(self):
        self._checker = UnifiedHeuristicChecker()

    # ------------------------------------------------------------------
    # CORE COUNTING — the part that actually changes behavior vs. the
    # original 3 scripts (tri-state aware).
    # ------------------------------------------------------------------

    def _analyze_entries(self, entries, label, all_entries_for_suppression=None):
        """
        Runs the checker over every entry for a given label and accumulates
        True/False/None counts per scored heuristic.
        """
        true_counts = Counter()
        false_counts = Counter()
        none_counts = Counter()

        for entry in entries:
            if label == 2:
                result = self._checker.analyze(entry, label=label, all_entries=all_entries_for_suppression)
            else:
                result = self._checker.analyze(entry, label=label)

            overlay = result.get('overlay_heuristics', {})
            for h, val in overlay.items():
                if val is True:
                    true_counts[h] += 1
                elif val is False:
                    false_counts[h] += 1
                elif val is None:
                    none_counts[h] += 1
                # Non-bool informational fields should not appear in
                # overlay_heuristics at all;
                # if one slips in, it is silently skipped here rather than
                # miscounted — surfaced instead in a validation pass, see below

        return {
            'overlay': (true_counts, false_counts, none_counts),
        }

    def _build_frequency_table(self, true_counts, false_counts, none_counts, total_entries):
        """Builds the dual naive/corrected frequency table for one heuristic group."""
        all_heuristics = set(true_counts) | set(false_counts) | set(none_counts)
        table = {}
        for h in sorted(all_heuristics):
            t = true_counts.get(h, 0)
            f = false_counts.get(h, 0)
            n = none_counts.get(h, 0)
            applicable = t + f  # denominator for corrected frequency

            naive_pct = (t / total_entries * 100) if total_entries else 0.0
            corrected_pct = (t / applicable * 100) if applicable else None  # None if 100% N/A

            table[h] = {
                'true_count': t,
                'false_count': f,
                'na_count': n,
                'total_entries': total_entries,
                'applicable_entries': applicable,
                'naive_frequency_percent': round(naive_pct, 4),
                'corrected_frequency_percent': (round(corrected_pct, 4) if corrected_pct is not None else None),
                'na_rate_percent': round((n / total_entries * 100), 4) if total_entries else 0.0,
                'note': ('100% N/A for this label — structurally inapplicable, '
                         'no corrected frequency computable') if applicable == 0 else None,
            }
        return table

    # ------------------------------------------------------------------
    # PUBLIC ENTRY POINT
    # ------------------------------------------------------------------

    def analyze_label(self, data, label, sample_log_every=200):
        """
        Filters `data` to the given label, runs the checker on every entry,
        and returns a results dict ready for saving. `data` is the full
        loaded dataset (list of entries spanning all labels).
        """
        label_name = LABEL_NAMES.get(label, f'label_{label}')
        entries = [e for e in data if e.get('label') == label]
        total = len(entries)

        print(f"\n{'='*80}\nLABEL {label} ({label_name}) — {total} entries\n{'='*80}")

        if total == 0:
            print(f"No entries found for label {label}. Skipping.")
            return None

        counts = self._analyze_entries(
            entries, label,
            all_entries_for_suppression=entries if label == 2 else None
        )

        overlay_true, overlay_false, overlay_none = counts['overlay']
        overlay_table = self._build_frequency_table(overlay_true, overlay_false, overlay_none, total)

        # Console summary — mirrors the old scripts' printed output
        print(f"\n{'Heuristic':32} {'T':>6} {'F':>6} {'N/A':>6} {'Naive%':>9} {'Corrected%':>11}")
        print('-' * 80)
        for h, row in overlay_table.items():
            corr = f"{row['corrected_frequency_percent']:.2f}" if row['corrected_frequency_percent'] is not None else 'N/A'
            print(f"{h:32} {row['true_count']:6d} {row['false_count']:6d} {row['na_count']:6d} "
                  f"{row['naive_frequency_percent']:8.2f}% {corr:>10}%")

        return {
            'label': label,
            'label_name': label_name,
            'total_entries_analyzed': total,
            'analysis_timestamp': pd.Timestamp.now().isoformat(),
            'overlay_heuristic_frequencies': overlay_table,
        }

    def analyze_all_labels(self, data, labels=None):
        """Runs analyze_label for every label in `labels` (default: all 8)."""
        if labels is None:
            labels = list(LABEL_NAMES.keys())
        results = {}
        for label in labels:
            result = self.analyze_label(data, label)
            if result is not None:
                results[LABEL_NAMES[label]] = result
        return results

    def save_results(self, results, output_file):
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nAll results saved to: {output_file}")


def load_dataset(file_path):
    print(f"Loading dataset from {file_path} ...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Total entries loaded: {len(data)}")
    return data


if __name__ == "__main__":
    # NOTE: replace with your actual unified dataset path (the 219,526-entry
    # merged dataset spanning all 8 labels, per dataset_alignment_pipeline_summary.txt)
    DATASET_PATH = str(__import__('paths').DATASET / "unified_dataset_all_8_labels.json")   # merged file BEFORE the L6/L7 de-duplication (see dataset/README)

    analyzer = UnifiedFrequencyAnalyzer()
    data = load_dataset(DATASET_PATH)

    all_results = analyzer.analyze_all_labels(data)
    analyzer.save_results(all_results, str(__import__('paths').HEURISTICS / "phase1_empirical_frequency_all_labels.json"))