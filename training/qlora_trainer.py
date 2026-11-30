#!/usr/bin/env python3
"""
full_scale_train.py
======================
Full-scale fine-tuning script, built on everything verified through the
dry-run process (see project decision log):

  - Role-stripped input (prompt_format.py) -- the only variant used.
  - tx_roles-inclusive target schema (target_format.py).
  - Class-weighted loss (class_weights.py + WeightedWindowDataCollator)
    correcting for the remaining label imbalance (Label 1 ~17x Label 5
    even after downsample.py's stratified reduction) AND the separate
    tx_roles tag-level imbalance ("normal" dominating within windows).
    Weights use INVERSE-SQRT frequency (not plain inverse frequency),
    deliberately chosen to correct the imbalance without the volatility
    risk a full inverse-frequency 17x weight swing could cause on a
    LoRA adapter's limited capacity.
  - Early stopping on VAL LOSS (not val macro-F1 -- too expensive/noisy
    to compute during training since it requires generation, not just a
    forward pass; not fixed epochs -- imbalanced classes + tx_roles make
    a good epoch count hard to guess in advance). Generous epoch CEILING
    as a safety bound. AS OF THIS CYCLE (Fix 4), a cheap periodic
    GENERATION-BASED label-accuracy proxy is ALSO computed and logged
    (not used to gate early stopping directly, but surfaced prominently
    in logs/stats so a collapsing run is visible DURING training, not
    only after the multi-hour job finishes) -- see Fix 4 discussion below.
  - Adapter-only checkpointing (small, fast) -- keep the last few plus
    the best-by-val-loss, with a final full merge+save at the very end.
  - Same generation-time fixes already verified in the dry run: correct
    chat template usage, explicit max_length override, repetition_penalty
    + no_repeat_ngram_size (dry-run testing confirmed these do NOT
    resolve the small-scale key-mangling issue -- that was found to be a
    genuine training-SCALE problem, not a decoding-parameter problem --
    but they remain sound, low-cost safety nets regardless, and are kept
    here unconditionally).

===============================================================================
FIXES APPLIED THIS CYCLE (see project decision log / handoff brief for the
full Run 1 / Run 2 collapse history that motivated these):

FIX 1 (class_weights.py): compute_label_weights() now normalizes labels via
normalize_label() before counting, so the weight-computation key space can
never silently diverge from the weight-LOOKUP key space (used in
data_collator.py). Closes a silent-failure gap where a label's class-
imbalance correction could be dropped entirely (fallback weight 1.0) with
no exception raised, if raw label casing/typing was ever inconsistent.

FIX 2 (data_collator.py + this file): the label span (1-2 tokens: a digit
0-7 or "benign") was being diluted to near-irrelevance inside a SINGLE
weighted-average loss dominated by ~150-200 other equal-weight scored
tokens (hash fields + tx_roles entries + JSON structure) per example. This
is suspected as the REAL root cause of majority-class collapse in BOTH
prior runs (power=0.5 AND power=1.0 both collapsed -- diluting the signal
underneath the power knob would explain why neither strength "worked").
FIX: label-span loss and roles/structure-span loss are now computed as TWO
SEPARATE terms and combined via an explicit --label-loss-alpha mixing
coefficient (default 0.3), giving label prediction a GUARANTEED, TUNABLE
floor of gradient influence regardless of window size / tx_roles count.

FIX 3 (documented, not code-changed this cycle): tx_roles weighting's
per-example influence is diluted by window size in a related but distinct
way (a rare tag correction in a 40-tx window moves the batch-level loss
less than the same correction in a 5-tx window, purely from denominator
size). Flagged as a secondary-order concern -- not fixed this cycle, since
Fix 2 addresses the higher-priority label-collapse risk first; revisit if
tx_roles rare-tag recall specifically remains weak after this run.

FIX 4 (this file): a cheap, NON-full-val-set generation-based label-
accuracy proxy is computed every N eval steps (--proxy-eval-every-n-evals,
default: every eval), on a small FIXED subset of val windows
(--proxy-eval-n-windows, default 40) -- catching the EXACT failure mode
that made eval_loss alone an unreliable stopping signal last time (Run 1's
majority-class collapse still showed a converged/good eval_loss, per the
handoff brief, since val was left at its true imbalanced distribution and
a majority-class predictor can still score well on token-level cross-
entropy while being useless at the task). This proxy is LOGGED prominently
and dumped to a running JSON file every time it's computed, so a human
watching a long unattended run (or resuming after it finishes) can catch
collapse EARLY rather than discovering it only after
evaluate_model.py runs post-hoc. It does not currently GATE early
stopping automatically (kept as a human-in-the-loop signal, since a fully
automatic collapse-detection heuristic risks its own false-positive/
false-negative failure modes) -- see training_log.txt / proxy_eval_log.json
for what to watch.

FIX 5 / FIX 6 (this file + data_collator.py): substantially expanded
logging and on-disk diagnostics, so a bug (not just a training-quality
issue) can be caught DURING a run rather than discovered after a multi-
hour job completes:
  - class_weights.weight_diagnostics_report() is computed and dumped to
    disk BEFORE training starts (Step 2), so the actual weights/counts
    used for this specific run are inspectable independent of any live
    process.
  - WeightedWindowDataCollator now accepts a shared `stats` dict, mutated
    in-place with running counters (label-weight fallback count, zero-
    label-tokens-found count) -- dumped to disk periodically (Step 7)
    alongside the proxy eval log, so a silent per-example failure
    (e.g. a specific window's label span failing to tokenize as expected)
    is visible during the run, not just theoretically possible.
  - Every major step still prints clearly delimited section headers and
    is duplicated to training_log.txt (unchanged from before), but now
    ALSO periodically flushes a machine-readable run_diagnostics.json
    with the latest values of every stat being tracked, so a crashed or
    killed run still leaves behind a inspectable snapshot of its last
    known state.
===============================================================================

Usage:
    python full_scale_train.py \
        --train-file final_merged_splits_v2/train_final_merged.json \
        --val-file final_merged_splits_v2/val_final_merged.json \
        --output-dir full_scale_output_v2 \
        --max-epochs 15 \
        --early-stopping-patience 5 \
        --weight-power 0.5 \
        --label-loss-alpha 0.3 \
        --use-flash-attention-2
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import argparse
import gc
import json
import random
import sys
import time
from loss import weighted_label_role_loss  # training/loss.py


def print_section(title):
    print(f"\n{'='*70}\n{title}\n{'='*70}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--model-id", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=17920,
                         help="VERIFIED SAFE ceiling on this project's GPU (RTX A4500, 20GB) via "
                              "gpu_memory_probe.py's nvidia-smi-trusted measurement, WITH "
                              "Flash Attention 2 + logits_to_keep active: 17,920 tokens, with "
                              "~2.6GB real headroom, stable across 10/10 repeated steps. This "
                              "comfortably covers the real data's observed max (~17,520 tokens) -- "
                              "NO filtering/downsampling of long examples (e.g. Label 6's tail) "
                              "should be needed for memory reasons with this configuration.")
    parser.add_argument("--output-dir", default="full_scale_output")
    parser.add_argument("--max-epochs", type=int, default=15,
                         help="Safety ceiling -- early stopping should trigger well before this in practice.")
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                         help="Stop if val loss hasn't improved for this many consecutive eval checkpoints. "
                              "DEFAULT CHANGED from 3 to 5 this cycle -- per project decision log, patience=3 "
                              "may have contributed to Run 1 stopping (epoch 1.92) before harder discriminative "
                              "learning had a chance to happen.")
    parser.add_argument("--eval-steps", type=int, default=500,
                         help="Run eval (and check early-stopping) every N training steps. "
                              "DEFAULT CHANGED from 200 to 500 this cycle -- observed in a real run "
                              "(see project decision log): a full trainer.evaluate() pass over the "
                              "entire 2,817-window val set took ~61 MINUTES per checkpoint "
                              "(eval_samples_per_second ~0.77 -- this is a 3B model doing a full "
                              "forward pass at up to 17,920 tokens per example, not batched during "
                              "eval either), plus ~5 more minutes for the FIX 4 proxy eval on top. "
                              "At eval_steps=200, that was ~124 eval checkpoints x ~66 min = ~5.7 DAYS "
                              "spent on eval alone across the planned 15-epoch ceiling -- eval "
                              "overhead was consuming roughly 40%% of total wall-clock time. Combined "
                              "with --eval-subset-size (below) to also shrink the cost PER checkpoint, "
                              "not just how often it runs.")
    parser.add_argument("--eval-subset-size", type=int, default=300,
                         help="NEW this cycle: instead of running trainer.evaluate() over the FULL "
                              "val set at every eval checkpoint (observed to take ~61 minutes on the "
                              "full 2,817-window val set in a real run -- see --eval-steps help), use "
                              "a FIXED, STRATIFIED subset of this size for eval DURING training. This "
                              "keeps early-stopping/eval_loss tracking cheap enough to run at a "
                              "reasonable cadence. The FULL val set is still used for the FINAL "
                              "trainer.evaluate() call after training completes (see Step 8), so the "
                              "reported final eval_loss and the adapter selection logic are still "
                              "grounded in the true full val distribution -- only the DURING-training "
                              "monitoring cadence is subsampled, for cost reasons. Set to 0 or a value "
                              ">= the full val set size to disable subsetting and use the full val set "
                              "at every checkpoint (the OLD, slower behavior).")
    parser.add_argument("--save-total-limit", type=int, default=3,
                         help="Keep at most this many checkpoints on disk (oldest deleted first), "
                              "PLUS the best-by-val-loss checkpoint is always kept regardless of age.")
    parser.add_argument("--lr", type=float, default=8e-5,
                         help="DEFAULT LOWERED from 1.5e-4 to 8e-5 this cycle -- a real training run "
                              "showed a genuine instability collapse: eval_loss degraded for TWO "
                              "consecutive checkpoints in a row (0.030 -> 0.043 -> 0.059), accompanied "
                              "by real gradient-norm spikes (169.4, 48.4, 34.5, 13.2, 10.3 across a "
                              "~900-step window) and a proxy-eval accuracy collapse (92.5%% -> 7.5%%) "
                              "with garbled/hallucinated generation output (corrupted hex hashes, "
                              "malformed JSON keys, non-ASCII characters injected into hash strings, "
                              "invented URLs never part of the schema). This pattern -- eval_loss "
                              "degrading + large grad_norm spikes + garbled generation -- is a classic "
                              "signature of LR-too-high instability, NOT class imbalance (imbalance "
                              "collapse looks different: majority-class prediction with a DECEPTIVELY "
                              "GOOD eval_loss, per this project's earlier Run 1/Run 2 history -- this is "
                              "the opposite pattern, a genuinely WORSENING eval_loss). Lowered as a "
                              "direct, evidence-based response, paired with --warmup-ratio and "
                              "--max-grad-norm below.")
    parser.add_argument("--lr-scheduler-type", type=str, default="linear",
                        help="v7: pass 'cosine' for cosine decay to ~0 (reduces the "
                             "late-training overfit seen in v15). Default 'linear' keeps "
                             "prior behavior.")
    parser.add_argument("--raft-store", type=str, default=None,
                        help="v17 RAFT: path to raft_splits_v7/train_windows.json. When "
                             "set, prompts are rendered by raft_format_prompt (retrieved "
                             "context spliced in at each row's window['raft_tier']). "
                             "Rows need 'raft_neighbours'/'raft_tier' (build_raft_dataset.py).")
    parser.add_argument("--raft-routed", action="store_true", default=False,
                        help="2026-09-22 RAG rebuild: use format_prompt_routed (content_router "
                             "on the window's own transactions, unified KB, no neighbour "
                             "search/store) instead of the k-NN raft_format_prompt path. Rows "
                             "need 'raft_tier' only (build_raft_dataset_v2.py). Mutually "
                             "exclusive with --raft-store; takes priority if both are passed.")
    parser.add_argument("--raft-routed-store", type=str, default=None,
                        help="TRAIN windows JSON to draw tier3 worked examples from (routed "
                             "retrieval, reinstated 2026-09-22 -- see "
                             "raft_prompt.pick_worked_examples). Only used with --raft-routed. "
                             "Should be the SAME final_merged train split --train-file's "
                             "raft_tier rows were built from (never val/test, to avoid showing "
                             "the model its own eval answers as examples). Omit to render tier3 "
                             "without worked examples (heuristics+weights+MI only).")
    parser.add_argument("--warmup-ratio", type=float, default=0.03,
                         help="NEW this cycle: fraction of total training steps used to linearly ramp "
                              "the learning rate up from 0 to --lr, before the normal (linear decay) "
                              "schedule takes over. Previously UNSET (zero warmup) -- the LoRA adapter's "
                              "freshly-initialized weights were receiving FULL-STRENGTH updates from "
                              "step 0, before Adam's running moment estimates had a chance to "
                              "stabilize. This is a standard, well-established contributor to early-"
                              "training gradient instability, and a real training run showed exactly "
                              "this failure signature (see --lr's help text). 0.03 (3%% of total steps) "
                              "is a conservative, commonly-used default.")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                         help="NEW this cycle: EXPLICIT gradient clipping threshold, tightened from "
                              "HF's implicit default (1.0) to 0.5. Previously this was never set "
                              "explicitly in this script -- relying silently on the default. The "
                              "PRE-CLIP grad_norm values logged during a real run (169.4, 48.4, 34.5, "
                              "13.2, 10.3) show clipping WAS engaging repeatedly even at the 1.0 "
                              "default, but the model still visibly degraded across those same steps -- "
                              "suggesting the 1.0 threshold wasn't tight enough to prevent CUMULATIVE "
                              "damage from repeated large clipped updates. Tightening to 0.5 is a "
                              "direct, evidence-based response, not a default left unexamined.")
    parser.add_argument("--max-normal-txns", type=int, default=None,
                         help="LEGACY global cap: same max_normal for EVERY window label "
                              "(including benign). Prefer --max-normal-txns-attack + "
                              "--max-normal-txns-benign for label-conditional capping (attack "
                              "windows often have ~20-24 background normals; benign windows "
                              "are ALL normals, so a global 0 would empty them). If the "
                              "split flags are set, they take precedence and this global is "
                              "ignored. Default None = no global cap. "
                              "CRITICAL: whatever capping policy you train with MUST be "
                              "passed consistently to evaluate_model.py.")
    parser.add_argument("--max-normal-txns-attack", type=int, default=None,
                         help="Label-conditional cap for ATTACK windows (labels 0-7): max "
                              "number of normal/untagged transactions kept. Role-tagged "
                              "attacker/victim/profit/oracle txs are ALWAYS kept. Must be "
                              "passed together with --max-normal-txns-benign. Typical trial: "
                              "2 (cuts labels 3-6 from ~24 normals down to 2).")
    parser.add_argument("--max-normal-txns-benign", type=int, default=None,
                         help="Label-conditional cap for BENIGN windows only. Benign windows "
                              "have no role-tagged txs, so this is the only thing keeping "
                              "them non-empty. Must be passed together with "
                              "--max-normal-txns-attack. Typical trial: 5.")
    parser.add_argument("--weight-power", type=float, default=0.5,
                         help="tx_roles + label class-weighting strength (see class_weights.py). "
                              "0.5 = gentle inverse-sqrt (compresses the real ~17x label imbalance to ~4x). "
                              "1.0 = full inverse-frequency (uncompressed ~17x). "
                              "HISTORY: Run 1 used 0.5 and collapsed to majority-class prediction. Run 2 "
                              "tried 1.0 (more aggressive) and collapsed WORSE (total degenerate output). "
                              "Neither strength alone fixed collapse -- this cycle's real fix is Fix 2 "
                              "(--label-loss-alpha below), which addresses a token-count DILUTION problem "
                              "that sat underneath this `power` knob regardless of its setting. Reverting to "
                              "0.5 (the gentler setting) on the newly re-split/re-downsampled data, now WITH "
                              "Fix 1 and Fix 2 active, is this cycle's plan -- see project decision log.")
    parser.add_argument(
        "--label-weight-boost",
        action="append",
        default=None,
        metavar="LABEL:MULT",
        help="Optional error-driven boost ON TOP of inverse-freq label weights. "
             "Repeatable. Format LABEL:MULT (e.g. --label-weight-boost 0:1.75). "
             "Only the named label's weight is multiplied; other labels keep their "
             "exact inverse-freq weights (no re-mean-normalization). Used for v10 "
             "to raise Label 0 cost after v9 showed ~250 true-0->benign dumps.",
    )
    parser.add_argument("--label-loss-alpha", type=float, default=0.15,
                         help="DEFAULT LOWERED from 0.3 to 0.15 this cycle, after a real, isolated "
                              "elimination process: (1) the LR/warmup/max-grad-norm fixes tried "
                              "previously did NOT prevent a real instability collapse -- if anything, "
                              "the collapse happened EARLIER and WORSE with those fixes active, "
                              "arguing against 'LR too high' as the root cause; (2) a health check on "
                              "checkpoint-1000 showed Label 5 (rarest, highest class weight 1.95) and "
                              "Label 6 (common, weight 0.75) scoring IDENTICALLY, arguing against class "
                              "imbalance as the cause; (3) a targeted scan of the exact training "
                              "windows at the collapse's step range (using the sampler's deterministic "
                              "ordering) found ZERO data-corruption anomalies (all role-hash targets "
                              "correctly matched real transaction hashes, all labels valid, no empty "
                              "windows) -- ruling out a single poisoned example. This leaves the "
                              "TWO-TERM LOSS DESIGN ITSELF as the most likely remaining mechanism: "
                              "label_loss is a weighted mean over only 1-2 tokens per example, and "
                              "Label 5's class weight (1.95, the HIGHEST in the dataset) means a hard/"
                              "ambiguous Label 5 example produces a small-denominator, high-multiplier "
                              "gradient on this term specifically -- a textbook spike-prone "
                              "combination, independent of base learning rate (consistent with LR "
                              "changes not having helped). Lowering alpha directly shrinks this "
                              "volatile term's SHARE of the combined gradient without touching the "
                              "data or the learning rate, keeping this as an ISOLATED, cleanly-"
                              "attributable experiment. "
                              "FIX 2 (new this cycle): mixing coefficient for the two-term loss: "
                              "loss = alpha * label_loss + (1 - alpha) * roles_and_structure_loss. "
                              "label_loss is computed ONLY over the label value span's tokens (class-"
                              "weighted per class_weights.compute_label_weights); roles_and_structure_loss "
                              "covers everything else scored (hash fields + tx_roles + JSON structure, "
                              "tx_roles-tag-weighted per class_weights.compute_tx_role_weights). This "
                              "guarantees label prediction a FIXED floor of gradient influence, independent "
                              "of how many tx_roles entries a given window happens to have (previously, the "
                              "label span's influence was diluted to near-nothing by whatever else was in the "
                              "same weighted average -- see Fix 2 docstring in data_collator.py for the full "
                              "diagnosis). 0.3 is a reasonable starting point (label matters a lot, but "
                              "roles/structure -- including tx_roles rare-tag recall, this project's other "
                              "headline metric -- still needs real gradient signal too); tune based on "
                              "observed proxy-eval label accuracy vs tx_roles rare-tag recall trade-off.")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=None,
                         help="NEW this cycle: batch size for eval passes (trainer.evaluate() during "
                              "training and the final full-val-set eval), SEPARATE from --batch-size "
                              "(train). Eval has no backward pass and no optimizer state, so it can "
                              "often tolerate a larger batch than train on the same GPU -- but it's "
                              "NOT free: WeightedLossTrainer.compute_loss's logits_to_keep is set to "
                              "the LARGEST scored-region length in a batch (see that method's "
                              "docstring), so a larger eval batch containing even one long-sequence "
                              "outlier will still cost roughly as much memory as processing that one "
                              "long example alone -- just amortized over more examples per forward "
                              "pass, which is where the speedup comes from. Defaults to None, which "
                              "falls back to --batch-size (the OLD, safe behavior) if not explicitly "
                              "set -- only increase this after confirming (e.g. via nvidia-smi during "
                              "a short test eval) that your GPU has headroom for it, since an OOM "
                              "during eval will crash the whole run, including work already done.")
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                         help="NEW this cycle (OOM-safety): path to a specific checkpoint directory "
                              "(e.g. full_scale_output_v2/checkpoint-1500) to resume training from, or "
                              "the string 'auto' to automatically resume from the LATEST checkpoint "
                              "found in --output-dir if one exists. This is the SAFE way to recover "
                              "from an OOM or any other crash mid-training: HF's Trainer already saves "
                              "full training state (optimizer, scheduler, RNG, global_step) at every "
                              "save_steps interval (== --eval-steps), not just model weights -- so "
                              "resuming continues training from EXACTLY where it left off, rather than "
                              "restarting from epoch 0. Recovering an OOM'd run should always be done "
                              "via a FRESH process invocation with this flag set, never by trying to "
                              "keep training in the same (potentially CUDA-context-corrupted) process "
                              "that just OOM'd -- see the OOM handling around trainer.train() below for "
                              "why. Omit (default None) for a normal fresh run.")
    parser.add_argument("--warm-start-adapter", type=str, default=None,
                         help="Path to a previously-trained LoRA adapter directory (e.g. "
                              "full_scale_output_v19/checkpoint-4200) whose WEIGHTS should be loaded as "
                              "this run's starting point, WITHOUT reusing its optimizer/scheduler state. "
                              "Use this (not --resume-from-checkpoint) for a short continuation run with "
                              "a different --max-epochs/config than the original run: --resume-from-"
                              "checkpoint loads the checkpoint's cached scheduler state into a NEWLY "
                              "built schedule sized for THIS run's --max-epochs, which produces a real "
                              "LR discontinuity (verified empirically) whenever the total step count "
                              "differs from the original run. --warm-start-adapter instead loads only "
                              "the trained weights, then builds a completely fresh optimizer + scheduler "
                              "from scratch for this run's own args (e.g. a short 1-epoch continuation "
                              "with its own small warmup/decay) -- the correct way to do 'train a bit "
                              "more with a fix applied' without corrupting the LR curve. Mutually "
                              "exclusive with --resume-from-checkpoint in intent (only one should be set).")
    parser.add_argument("--use-flash-attention-2", action="store_true", default=False,
                         help="Load the model with attn_implementation='flash_attention_2' instead of "
                              "default SDPA attention. STRONGLY RECOMMENDED if available (run "
                              "check_flash_attention_availability.py first) -- gpu_memory_probe.py "
                              "measured standard attention hitting a hard ~6,144-token ceiling on a "
                              "20GB GPU even with gradient checkpointing enabled, well below this "
                              "project's real data max (~17,520 tokens). Flash Attention 2 avoids "
                              "materializing the full attention matrix and should substantially raise "
                              "this ceiling.")
    parser.add_argument("--proxy-eval-n-windows", type=int, default=40,
                         help="FIX 4 (new this cycle): number of val windows to run a REAL generation "
                              "pass on (not just a forward-pass loss) every eval checkpoint, to compute "
                              "a cheap label-accuracy proxy DURING training. Kept small deliberately -- "
                              "this is NOT a substitute for evaluate_model.py's full test-set evaluation, "
                              "only a canary to catch majority-class collapse (or other gross failure "
                              "modes) WHILE training is still running, since eval_loss alone was "
                              "confirmed (Run 1) to look fine even during a real collapse.")
    parser.add_argument("--proxy-eval-every-n-evals", type=int, default=2,
                         help="FIX 4: run the generation-based proxy every N eval checkpoints. "
                              "DEFAULT CHANGED from 1 to 2 this cycle -- the proxy eval itself costs "
                              "~5 minutes per run (40 windows x real generation), and with eval_steps "
                              "now larger (500, was 200), running the proxy at EVERY checkpoint is "
                              "less necessary for catching collapse early while still adding cost. "
                              "Every-2nd-checkpoint still gives frequent collapse detection without "
                              "doubling the generation overhead on top of the already-reduced eval "
                              "cadence.")
    parser.add_argument("--proxy-eval-max-new-tokens", type=int, default=256,
                         help="FIX 4: generation budget for the proxy eval. Raised from 64 to 256 "
                              "so proxy can reach past explanation into tx_roles (now required in "
                              "the prompt schema). Still far below evaluate_model.py's 1024 -- proxy "
                              "is a collapse canary, not full eval. Label is near the start of the "
                              "JSON so label proxy still works if generation truncates later.")
    parser.add_argument("--proxy-eval-repetition-penalty", type=float, default=1.0,
                         help="DEFAULT 1.0 (disabled). Generation-time only -- no effect on training "
                              "loss/weights. Values >1.0 with no_repeat_ngram>0 were confirmed to "
                              "poison JSON schema generation at eval (prompt already contains schema "
                              "key n-grams). Keep aligned with evaluate_model.py defaults.")
    parser.add_argument("--proxy-eval-no-repeat-ngram-size", type=int, default=0,
                         help="DEFAULT 0 (disabled). HF bans n-grams that already appear in the "
                              "prompt for decoder-only models; schema keys in the instructions then "
                              "cannot be re-emitted. Keep 0. Generation-time only.")
    args = parser.parse_args()

    # Label-conditional caps: both split flags must be set together (or
    # neither). If set, they override --max-normal-txns. Benign MUST have
    # its own cap -- a global 0 would empty every benign window.
    split_atk = args.max_normal_txns_attack is not None
    split_ben = args.max_normal_txns_benign is not None
    if split_atk != split_ben:
        print(
            "FATAL: --max-normal-txns-attack and --max-normal-txns-benign must "
            "be set TOGETHER (or neither). Benign windows are all-normals; "
            "attack windows are not -- they need separate caps."
        )
        sys.exit(1)
    if split_atk and args.max_normal_txns is not None:
        print(
            "NOTE: --max-normal-txns-attack/--max-normal-txns-benign are set; "
            f"ignoring legacy --max-normal-txns={args.max_normal_txns}."
        )
        args.max_normal_txns = None

    # ---- Persistent log file, so a multi-hour unattended run's progress can be
    # checked later without needing the terminal still open (tail -f the file,
    # or just open it later). All print() output is duplicated to this file. ----
    import datetime
    import os
    # Quiet HF generation spam during proxy eval so training_log progress stays readable.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "training_log.txt")
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)  # line-buffered, so tail -f works live

    # FIX 5/6: separate machine-readable diagnostics files, updated
    # periodically throughout the run (not just at the end), so a killed
    # or crashed process still leaves behind an inspectable last-known-state
    # snapshot rather than nothing at all.
    run_diagnostics_path = os.path.join(args.output_dir, "run_diagnostics.json")
    proxy_eval_log_path = os.path.join(args.output_dir, "proxy_eval_log.json")
    collator_stats_path = os.path.join(args.output_dir, "collator_stats_snapshot.json")
    component_loss_log_path = os.path.join(args.output_dir, "component_loss_log.json")
    component_loss_history = []  # FIX 5/6 (patched): running history of mean label/roles/combined
                                   # loss per logging_steps interval -- populated by on_log below.

    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = Tee(sys.__stdout__, log_file)
    print(f"=== Run started: {datetime.datetime.now().isoformat()} ===")
    print(f"Logging to: {log_path} (check this file's timestamps/content to gauge progress "
          f"on a long unattended run, e.g. `tail -f {log_path}` from another terminal)")
    print(f"Diagnostics snapshots will be written to:")
    print(f"  {run_diagnostics_path} (overall run state, updated periodically)")
    print(f"  {proxy_eval_log_path} (FIX 4: generation-based label-accuracy proxy history)")
    print(f"  {collator_stats_path} (FIX 5/6: collator-level per-example warning counters)")
    print(f"  {component_loss_log_path} (FIX 5/6: label_loss vs roles_loss vs combined_loss history)")

    run_diagnostics = {
        "run_started_at": datetime.datetime.now().isoformat(),
        "args": vars(args),
        "status": "starting",
    }

    def dump_run_diagnostics():
        """FIX 6: called periodically so this file always reflects the
        LATEST known state, even if the process is later killed/crashes --
        never left stale from run-start only."""
        run_diagnostics["last_updated_at"] = datetime.datetime.now().isoformat()
        with open(run_diagnostics_path, "w", encoding="utf-8") as f:
            json.dump(run_diagnostics, f, indent=2, default=str)

    dump_run_diagnostics()

    try:
        import torch
        from transformers import (
            AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
            TrainingArguments, Trainer, EarlyStoppingCallback, TrainerCallback,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    except ImportError as e:
        print(f"FATAL: missing dependency: {e}")
        run_diagnostics["status"] = "failed_import"
        run_diagnostics["error"] = str(e)
        dump_run_diagnostics()
        sys.exit(1)

    from prompt_format import format_prompt as _format_prompt_bare
    if args.raft_routed:
        from raft_format_prompt_routed import make_raft_format_prompt_routed
        format_prompt_role_stripped = make_raft_format_prompt_routed(store_path=args.raft_routed_store)
        print("[RAG rebuild] prompts rendered via format_prompt_routed (content_router, "
              "unified KB, per-row raft_tier)"
              + (f", tier3 worked examples from {args.raft_routed_store}"
                 if args.raft_routed_store else ", tier3 has NO worked examples (no store passed)"))
    elif args.raft_store:
        from raft_format_prompt import make_raft_format_prompt
        format_prompt_role_stripped = make_raft_format_prompt(args.raft_store)
        print(f"[v17 RAFT] prompts rendered via raft_format_prompt, store={args.raft_store}")
    else:
        format_prompt_role_stripped = _format_prompt_bare
    from data_collator import WeightedWindowDataCollator
    from class_weights import (
        load_and_compute_all_weights,
        weight_diagnostics_report,
        parse_label_weight_boost,
    )
    from target_format import normalize_label, validate_target_json

    # ---- Step 1: load data ----
    print_section("STEP 1: Loading data")
    with open(args.train_file, "r", encoding="utf-8") as f:
        train_windows = json.load(f)
    with open(args.val_file, "r", encoding="utf-8") as f:
        val_windows = json.load(f)
    print(f"Loaded {len(train_windows)} train windows, {len(val_windows)} val windows.")

    from collections import Counter
    train_label_dist = Counter(str(normalize_label(w.get("label"))) for w in train_windows)
    val_label_dist = Counter(str(normalize_label(w.get("label"))) for w in val_windows)
    print(f"Train label distribution (normalized): {dict(train_label_dist)}")
    print(f"Val label distribution (normalized): {dict(val_label_dist)}")

    run_diagnostics["n_train_windows"] = len(train_windows)
    run_diagnostics["n_val_windows"] = len(val_windows)
    run_diagnostics["train_label_dist"] = dict(train_label_dist)
    run_diagnostics["val_label_dist"] = dict(val_label_dist)
    dump_run_diagnostics()

    # ---- Step 2: compute class weights from REAL, FULL train data ----
    print_section("STEP 2: Computing class weights (inverse-sqrt frequency) + FIX 5/6 diagnostics dump")
    label_weight_boosts = {}
    for spec in (args.label_weight_boost or []):
        lab, mult = parse_label_weight_boost(spec)
        if lab in label_weight_boosts:
            raise SystemExit(
                f"FATAL: duplicate --label-weight-boost for label {lab!r} "
                f"({label_weight_boosts[lab]} then {mult})"
            )
        label_weight_boosts[lab] = mult
    if label_weight_boosts:
        print(f"Error-driven label weight boosts (no re-normalization): {label_weight_boosts}")
    label_weights, tx_role_weights = load_and_compute_all_weights(
        args.train_file,
        power=args.weight_power,
        label_weight_boosts=label_weight_boosts or None,
    )
    print(f"Label weights: {label_weights}")
    print(f"tx_role weights: {tx_role_weights}")
    print(
        "\nNote: weights computed from the FULL real train file, not a subset -- "
        "these are the actual weights that will be applied during training, not an "
        "estimate."
    )

    # FIX 5/6: full diagnostics report (raw vs normalized key counts, per-
    # label/tag counts+weights, and an explicit WARNING field if label-key
    # collapse was detected -- i.e. Fix 1 was actually load-bearing for
    # this specific train file, not just a defensive no-op) -- dumped to
    # disk BEFORE training starts, so it's inspectable independently of
    # any live process, and so a human can sanity-check the weights look
    # reasonable before committing to a multi-hour run.
    weight_diag = weight_diagnostics_report(
        args.train_file,
        power=args.weight_power,
        label_weight_boosts=label_weight_boosts or None,
    )
    weight_diag_path = os.path.join(args.output_dir, "weight_diagnostics.json")
    with open(weight_diag_path, "w", encoding="utf-8") as f:
        json.dump(weight_diag, f, indent=2)
    print(f"\nFull weight diagnostics report saved to {weight_diag_path}")
    if "WARNING" in weight_diag:
        print(f"\n*** {weight_diag['WARNING']} ***\n")
    run_diagnostics["label_weight_boosts"] = {str(k): v for k, v in label_weight_boosts.items()}
    run_diagnostics["weight_diagnostics_summary"] = {
        "label_key_collapse_detected": weight_diag["label_weighting"]["label_key_collapse_detected"],
        "n_normalized_label_classes": weight_diag["label_weighting"]["normalized_distinct_keys_seen"],
        "label_weight_boosts": run_diagnostics["label_weight_boosts"],
    }
    dump_run_diagnostics()

    # ---- Step 3: tokenizer ----
    print_section("STEP 3: Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.is_fast, "FATAL: need a fast tokenizer for offset-based masking/weighting."
    print(f"Tokenizer loaded: {args.model_id}")

    # ---- Step 4: model + LoRA ----
    print_section("STEP 4: Loading model (4-bit) and attaching LoRA")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # FIX (found via gpu_memory_probe.py investigation, prior cycle):
    # gradient checkpointing was NEVER actually being explicitly enabled in
    # earlier versions of this script/the dry run, despite comments
    # assuming it was active -- prepare_model_for_kbit_training() does
    # NOT turn it on by itself. Confirmed via direct probing that this
    # was a real gap. Explicitly enabling both is done further below,
    # right after LoRA is attached.

    model_load_kwargs = {"quantization_config": bnb_config, "device_map": {"": 0}}
    if args.use_flash_attention_2:
        model_load_kwargs["attn_implementation"] = "flash_attention_2"
        print(
            "Loading with attn_implementation='flash_attention_2' -- this avoids ever "
            "materializing the full seq_len x seq_len attention matrix, directly "
            "targeting the O(n^2)-ish memory scaling that gpu_memory_probe.py measured "
            "as the real bottleneck (6,144 tokens needed ~29.5GB; 8,192 OOM'd on a "
            "20GB card even WITH gradient checkpointing genuinely enabled)."
        )
    else:
        print(
            "Loading with default (SDPA) attention -- pass --use-flash-attention-2 "
            "if check_flash_attention_availability.py confirmed it's installed and "
            "supported, for substantially better memory scaling at long sequences."
        )

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_load_kwargs)
    except (ImportError, ValueError) as e:
        if args.use_flash_attention_2:
            print(
                f"\nFATAL: failed to load with flash_attention_2 ({e}). Run "
                "check_flash_attention_availability.py to diagnose, or omit "
                "--use-flash-attention-2 to fall back to default attention (with a "
                "correspondingly lower usable max_seq_length, per the memory probe's "
                "findings)."
            )
            run_diagnostics["status"] = "failed_model_load"
            run_diagnostics["error"] = str(e)
            dump_run_diagnostics()
            sys.exit(1)
        raise

    model = prepare_model_for_kbit_training(model)

    # Explicitly enable gradient checkpointing -- see FIX note above.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.warm_start_adapter:
        # Load previously-trained weights as this run's starting point, WITHOUT
        # touching the Trainer's optimizer/scheduler -- those get built fresh
        # below from this run's own TrainingArguments (num_train_epochs etc.),
        # unlike --resume-from-checkpoint which reuses the checkpoint's cached
        # scheduler state and corrupts the LR curve if the schedule shape
        # differs (verified empirically -- see --warm-start-adapter's help).
        print(f"\n--warm-start-adapter: loading trained weights from "
              f"{args.warm_start_adapter} (fresh optimizer/scheduler for this run)")
        model = PeftModel.from_pretrained(model, args.warm_start_adapter, is_trainable=True)
        model.print_trainable_parameters()
    else:
        lora_config = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # ---- Step 5: data collator (weighted) + Dataset wrapper ----
    print_section("STEP 5: Setting up weighted data collator")

    class SimpleWindowDataset(torch.utils.data.Dataset):
        """Identical pattern to dry_run_train.py's SimpleWindowDataset --
        just returns raw window dicts by index; all real tokenization/
        masking/weighting work happens per-batch inside the collator.

        NOTE on batching efficiency: length-based batch grouping is
        handled by a CUSTOM SAMPLER (LengthGroupedIndexSampler, see
        below), wired in via WeightedLossTrainer._get_train_sampler(),
        NOT via TrainingArguments(group_by_length=True) -- that built-in
        requires a HuggingFace datasets.Dataset with a named length
        column (or falls back to calling len(feature[model_input_name])
        on raw items), neither of which matches this project's dataset
        design (plain dicts, tokenized lazily inside the collator, not
        before).
        """
        def __init__(self, windows):
            self.windows = windows

        def __len__(self):
            return len(self.windows)

        def __getitem__(self, idx):
            return self.windows[idx]

    def estimate_window_length(window):
        """Cheap, PROPORTIONAL (not exact) length estimate for a window,
        used ONLY for length-grouping batches -- NOT for masking/
        tokenization itself (still done with the real tokenizer inside
        the collator). Character count of the raw transaction list is
        used as a fast proxy for real token count, avoiding a full
        tokenizer pass over all examples just to sort them.
        """
        return sum(len(json.dumps(tx)) for tx in window.get("transactions", []))

    class LengthGroupedIndexSampler(torch.utils.data.Sampler):
        """Yields INDIVIDUAL indices (not whole batches) in an order such
        that consecutive indices are similarly-sized.

        NOTE (carried forward from prior review): with
        --batch-size=1 (this project's current configured value), each
        "chunk" this sampler groups is a SINGLE example -- meaning the
        length-grouping has no effect within a single optimizer step at
        this batch size (there is no batch to group within). It remains
        harmless and is kept for forward-compatibility if batch_size is
        ever increased, but do not expect it to be smoothing anything at
        the current default configuration.
        """
        def __init__(self, lengths, batch_size, seed=42):
            self.lengths = lengths
            self.batch_size = batch_size
            self.seed = seed
            self.epoch = 0

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __len__(self):
            return len(self.lengths)

        def __iter__(self):
            rng = random.Random(self.seed + self.epoch)
            order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])

            chunks = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            rng.shuffle(chunks)

            for chunk in chunks:
                for idx in chunk:
                    yield idx

    train_dataset = SimpleWindowDataset(train_windows)

    # FIX (this cycle, eval-cost reduction): build a STRATIFIED subset of
    # val_windows for use as the DURING-TRAINING eval_dataset, separate
    # from the full val set used for the FINAL post-training eval. See
    # --eval-subset-size's help text for the full rationale (observed
    # ~61 minutes per full-val-set eval pass in a real run -- eval
    # overhead was consuming roughly 40% of total wall-clock time at the
    # old eval_steps=200 cadence).
    #
    # Stratification here reuses the EXACT SAME approach as FIX 8's
    # proxy-eval subset selection (round-robin across normalized labels)
    # -- the same "don't naively slice, the file might be sorted by
    # label" concern applies equally here: a during-training eval_loss
    # computed on an accidentally-skewed subset would be an unreliable
    # signal for EarlyStoppingCallback's decisions, which is exactly the
    # kind of silent problem this project has already been burned by
    # once (majority-class collapse with a deceptively fine eval_loss).
    def build_stratified_eval_subset(windows, n_target):
        if n_target <= 0 or n_target >= len(windows):
            return windows  # disabled / not smaller than full set -- use everything
        by_label = {}
        for w in windows:
            lbl = normalize_label(w.get("label"))
            by_label.setdefault(lbl, []).append(w)
        sorted_labels = sorted(by_label.keys(), key=str)
        subset = []
        idx_per_label = {lbl: 0 for lbl in sorted_labels}
        while len(subset) < n_target:
            made_progress = False
            for lbl in sorted_labels:
                if len(subset) >= n_target:
                    break
                bucket = by_label[lbl]
                i = idx_per_label[lbl]
                if i < len(bucket):
                    subset.append(bucket[i])
                    idx_per_label[lbl] = i + 1
                    made_progress = True
            if not made_progress:
                break
        return subset

    val_windows_for_training_eval = build_stratified_eval_subset(val_windows, args.eval_subset_size)
    eval_subset_label_dist = Counter(str(normalize_label(w.get("label"))) for w in val_windows_for_training_eval)
    print(f"\nDuring-training eval subset: {len(val_windows_for_training_eval)} of {len(val_windows)} "
          f"val windows (stratified across labels -- see --eval-subset-size). "
          f"Label distribution: {dict(eval_subset_label_dist)}")
    if len(val_windows_for_training_eval) < len(val_windows):
        print(f"NOTE: the FULL val set ({len(val_windows)} windows) is still used for the FINAL "
              f"post-training trainer.evaluate() call (Step 8) -- only DURING-training eval "
              f"checkpoints use this smaller subset, for cost reasons.")

    run_diagnostics["eval_subset_n_windows"] = len(val_windows_for_training_eval)
    run_diagnostics["eval_subset_label_dist"] = dict(eval_subset_label_dist)
    dump_run_diagnostics()

    val_dataset = SimpleWindowDataset(val_windows_for_training_eval)
    val_dataset_full = SimpleWindowDataset(val_windows)  # used only for the FINAL eval, Step 8

    train_lengths = [estimate_window_length(w) for w in train_windows]
    print(
        f"Computed proxy lengths for length-grouped batching -- "
        f"min={min(train_lengths)} max={max(train_lengths)} "
        f"(character-count proxy, not exact token count, used only for batch grouping)"
    )

    # FIX 5/6: shared, mutable stats dict passed into the collator, so
    # per-example diagnostic counters (label-weight fallback count, zero-
    # label-tokens-found count) accumulate DURING training and can be
    # dumped/inspected periodically, not just theoretically available.
    collator_stats = {}

    collator = WeightedWindowDataCollator(
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
        label_weights=label_weights,
        tx_role_weights=tx_role_weights,
        format_prompt_fn=format_prompt_role_stripped,
        stats=collator_stats,
        max_normal_transactions=args.max_normal_txns,
        max_normal_attack=args.max_normal_txns_attack,
        max_normal_benign=args.max_normal_txns_benign,
    )
    print("WeightedWindowDataCollator ready -- FIX 2: label span now tracked via a separate "
          "label_token_mask (used for its own loss term), tx_roles/structure spans still use "
          "the shared per-token `weights` tensor. FIX 5/6: collator_stats dict wired in for "
          "live per-example diagnostic counters.")
    if args.max_normal_txns_attack is not None:
        print(
            f"NEW this cycle: LABEL-CONDITIONAL normal-txn capping ACTIVE -- "
            f"attack labels 0-7: max_normal={args.max_normal_txns_attack}; "
            f"benign: max_normal={args.max_normal_txns_benign} "
            f"(resolved in window_filtering.resolve_max_normal; prompt+target share it)."
        )
    elif args.max_normal_txns is not None:
        print(f"NEW this cycle: normal-transaction capping ACTIVE, max_normal_txns="
              f"{args.max_normal_txns} -- windows with more than this many normal/untagged "
              f"transactions will have the excess trimmed (all labeled transactions always kept).")

    # ---- Step 6: custom Trainer applying two-term weighted loss (FIX 2) AND logits_to_keep ----
    class WeightedLossTrainer(Trainer):
        """Overrides two Trainer methods:

        _get_train_sampler: uses LengthGroupedIndexSampler instead of the
        default RandomSampler, so batches contain similarly-sized
        examples (see class docstring above for its current effect at
        batch_size=1).

        compute_loss: FIX 2 -- computes label-span loss and roles/
        structure-span loss as TWO SEPARATE terms:

            label_loss = weighted_mean(per_token_loss, over tokens where
                         label_token_mask==1, weighted by this example's
                         label_weights[label])
            roles_loss = weighted_mean(per_token_loss, over all OTHER
                         scored tokens, weighted by the existing per-
                         token `weights` tensor -- i.e. tx_roles tag
                         weights + 1.0 for JSON structure/hash fields)
            loss = label_loss_alpha * label_loss + (1 - label_loss_alpha) * roles_loss

        This guarantees the label prediction term contributes a FIXED
        proportion of the total loss regardless of how many other scored
        tokens (tx_roles entries, hash fields) happen to be in a given
        window -- directly addressing the token-count dilution problem
        diagnosed this cycle (see data_collator.py's Fix 2 docstring for
        the full root-cause analysis).

        Also still uses `logits_to_keep` to only compute logits/loss over
        the SCORED (non-masked) suffix of each sequence, not the full
        sequence -- CONFIRMED NECESSARY (prior cycle) via
        test_logits_to_keep_fix.py: without this, a 13,312-token sequence
        OOM'd outright; with it, the same length succeeded using only
        ~19.7GB (verified via nvidia-smi, since torch's own memory
        reporting was proven unreliable in this environment).

        BATCH SIZE > 1 SUPPORT for logits_to_keep requires the collator
        to use LEFT-PADDING (see data_collator.py), unchanged this cycle.
        """

        def _get_train_sampler(self, train_dataset=None):
            return LengthGroupedIndexSampler(train_lengths, batch_size=args.batch_size, seed=args.seed)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if "weights" not in inputs:
                raise KeyError(
                    "Expected 'weights' key in batch (from WeightedWindowDataCollator) "
                    "but it was missing -- check that the Trainer was constructed with "
                    "the WEIGHTED collator, not the plain WindowDataCollator."
                )
            if "label_token_mask" not in inputs:
                raise KeyError(
                    "Expected 'label_token_mask' key in batch (FIX 2, from the updated "
                    "WeightedWindowDataCollator) but it was missing -- check that "
                    "data_collator.py is the FIXED version (this cycle's Fix 2), not a "
                    "stale copy that only emits 'weights'."
                )
            weights = inputs.pop("weights")
            label_token_mask = inputs.pop("label_token_mask")
            labels = inputs["labels"]
            input_ids = inputs["input_ids"]
            batch_size, seq_len = input_ids.shape

            # For EACH example in the batch, find where its real scored
            # content begins (first non -100 label). With left-padding,
            # this index differs per example, but every example's real
            # content still ends at the SAME final index (seq_len - 1),
            # by construction of left-padding.
            first_scored_indices = []
            for i in range(batch_size):
                scored_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
                if len(scored_positions) == 0:
                    raise ValueError(
                        f"No scored (non-masked) positions found in example {i}'s labels -- "
                        "every token was -100. This should never happen for a well-formed "
                        "training example; check the collator/data for this window."
                    )
                first_scored_indices.append(scored_positions[0].item())

            min_first_scored_idx = min(first_scored_indices)
            logits_to_keep = seq_len - min_first_scored_idx

            model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
            outputs = model(**model_inputs, logits_to_keep=logits_to_keep)
            logits = outputs.logits  # [batch_size, logits_to_keep, vocab_size]

            labels_tail = labels[:, -logits_to_keep:]
            weights_tail = weights[:, -logits_to_keep:]
            label_mask_tail = label_token_mask[:, -logits_to_keep:]

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels_tail[..., 1:].contiguous()
            shift_weights = weights_tail[..., 1:].contiguous()
            shift_label_mask = label_mask_tail[..., 1:].contiguous()

            # Loss arithmetic (label term + role term, Eq. 4) lives in training/loss.py.
            label_class_weight_per_example = inputs.pop("_label_class_weight_per_example", None)
            if label_class_weight_per_example is None:
                raise KeyError(
                    "Expected '_label_class_weight_per_example' in batch inputs -- this must be "
                    "attached by CollatorWithLabelClassWeight (the wrapper around "
                    "WeightedWindowDataCollator constructed further below as `final_collator`) "
                    "so compute_loss can scale the label-loss term by each example's correct "
                    "class weight without re-deriving it from a flattened batch. If you're "
                    "seeing this, check that the Trainer was constructed with "
                    "data_collator=final_collator, not the raw `collator` object."
                )
            alpha = args.label_loss_alpha
            loss, label_loss, roles_loss, label_weight_sum, roles_weight_sum = weighted_label_role_loss(
                shift_logits, shift_labels, shift_weights, shift_label_mask,
                label_class_weight_per_example, alpha)

            # Stash component losses for logging (FIX 5/6) -- Trainer's
            # logging hook (below, via a callback) reads these off the
            # trainer instance after each compute_loss call.
            # FIX 5/6 (patched after review): accumulate a RUNNING SUM
            # since the last logging event, not just overwrite with the
            # latest micro-batch's value. compute_loss is called once per
            # MICRO-batch (every forward/backward pass), but on_log only
            # fires once per `logging_steps` OPTIMIZER steps (i.e. after
            # grad_accumulation_steps micro-batches each). Overwriting a
            # single scalar here would mean the printed component losses
            # reflect only the LAST micro-batch of however many were
            # accumulated in that window -- not representative of the
            # logged interval, and would look like noisy/unstable
            # component losses when it's actually just under-sampling.
            # Sums + counts accumulate here; on_log (below) computes the
            # mean and resets these back to zero.
            if not hasattr(self, "_label_loss_accum"):
                self._label_loss_accum = 0.0
                self._label_loss_accum_n = 0
                self._roles_loss_accum = 0.0
                self._roles_loss_accum_n = 0
                self._combined_loss_accum = 0.0
                self._combined_loss_accum_n = 0
            if label_weight_sum > 0:
                self._label_loss_accum += label_loss.detach().item()
                self._label_loss_accum_n += 1
            if roles_weight_sum > 0:
                self._roles_loss_accum += roles_loss.detach().item()
                self._roles_loss_accum_n += 1
            self._combined_loss_accum += loss.detach().item()
            self._combined_loss_accum_n += 1

            return (loss, outputs) if return_outputs else loss

    # Wrap the collator so every batch ALSO carries a per-example scalar
    # label-class-weight tensor (FIX 2 support) -- kept as a thin wrapper
    # rather than modifying WeightedWindowDataCollator further, since this
    # is purely a training-loop convenience (attaching a value the
    # collator technically already knows per-example via
    # tokenize_mask_and_weight's _debug_label_weight_applied field, just
    # not previously surfaced into the padded batch tensors).
    class CollatorWithLabelClassWeight:
        def __init__(self, base_collator, label_weights):
            self.base_collator = base_collator
            self.label_weights = label_weights

        def __call__(self, batch_windows):
            batch = self.base_collator(batch_windows)
            per_example_weights = []
            for w in batch_windows:
                lbl = normalize_label(w.get("label"))
                per_example_weights.append(self.label_weights.get(lbl, 1.0))
            batch["_label_class_weight_per_example"] = torch.tensor(per_example_weights, dtype=torch.float)
            return batch

    final_collator = CollatorWithLabelClassWeight(collator, label_weights)

    # ---- Step 6b: FIX 4 -- periodic generation-based proxy eval callback ----
    # FIX 8 (found during review): naively slicing val_windows[:N] risks
    # picking a subset that's accidentally dominated by one label, if the
    # val file happens to be sorted/grouped by label on disk (plausible
    # given how many separate assembly/merge/re-split scripts have
    # touched this project's data across phases). A proxy specifically
    # designed to DETECT majority-class collapse must not itself be
    # vulnerable to a false positive (subset is skewed but the model
    # isn't actually collapsed) or false negative (subset is diverse by
    # luck while the model is collapsed everywhere else) from this kind
    # of sampling artifact. Fix: stratify the proxy subset across labels
    # -- round-robin one window per label (in normalized-label order) up
    # to proxy_eval_n_windows total, reusing this project's existing
    # "stratify, don't naively slice" philosophy (same principle as
    # downsample.py's era x window-size stratification).
    def build_stratified_proxy_subset(windows, n_target):
        by_label = {}
        for w in windows:
            lbl = normalize_label(w.get("label"))
            by_label.setdefault(lbl, []).append(w)
        sorted_labels = sorted(by_label.keys(), key=str)
        subset = []
        idx_per_label = {lbl: 0 for lbl in sorted_labels}
        while len(subset) < n_target:
            made_progress = False
            for lbl in sorted_labels:
                if len(subset) >= n_target:
                    break
                bucket = by_label[lbl]
                i = idx_per_label[lbl]
                if i < len(bucket):
                    subset.append(bucket[i])
                    idx_per_label[lbl] = i + 1
                    made_progress = True
            if not made_progress:
                break  # exhausted every label's bucket before hitting n_target
        return subset

    fixed_proxy_windows = build_stratified_proxy_subset(val_windows, args.proxy_eval_n_windows)
    proxy_subset_label_dist = Counter(str(normalize_label(w.get("label"))) for w in fixed_proxy_windows)
    print(f"\nFIX 4 (patched with FIX 8 -- stratified subset selection): fixed proxy-eval subset "
          f"selected: {len(fixed_proxy_windows)} val windows, STRATIFIED round-robin across labels "
          f"(not a naive positional slice, to avoid a skewed/unrepresentative canary subset). "
          f"Same subset every eval checkpoint, so proxy accuracy changes reflect real model "
          f"changes, not sampling noise.")
    print(f"Proxy subset label distribution: {dict(proxy_subset_label_dist)}")
    run_diagnostics["proxy_subset_label_dist"] = dict(proxy_subset_label_dist)
    run_diagnostics["proxy_subset_n_windows"] = len(fixed_proxy_windows)
    dump_run_diagnostics()

    def extract_label_from_partial_json(generated_text):
        """Lenient, defensive extraction of the 'label' field from a
        possibly-incomplete/truncated generation (proxy eval uses a SMALL
        max_new_tokens budget, so the JSON may not be fully closed).
        Tries strict JSON parse first; falls back to a simple regex-free
        scan for '"label":' followed by a value, since that's always the
        FIRST field emitted per this project's fixed schema (target_format.py
        emits label first) -- so a short generation budget should almost
        always capture it even if the rest of the JSON is cut off.
        """
        try:
            obj = json.loads(generated_text)
            return obj.get("label")
        except json.JSONDecodeError:
            pass
        # Fallback: find the label value textually. Schema is always
        # {"label": <value>, ... -- value is either an int 0-7 or "benign".
        marker = '"label":'
        idx = generated_text.find(marker)
        if idx == -1:
            return None
        remainder = generated_text[idx + len(marker):].strip()
        if remainder.startswith('"'):
            end = remainder.find('"', 1)
            if end == -1:
                return None
            val = remainder[1:end]
            return "benign" if val.strip().lower() == "benign" else None
        else:
            digits = ""
            for ch in remainder:
                if ch.isdigit():
                    digits += ch
                elif digits:
                    break
                elif ch in " \t\n":
                    continue
                else:
                    break
            if digits == "":
                return None
            try:
                return int(digits)
            except ValueError:
                return None

    proxy_eval_history = []

    def run_proxy_eval(trainer_instance, global_step):
        """FIX 4: generates (not just forward-passes) on a small fixed val
        subset and computes label accuracy + per-class prediction
        distribution -- specifically designed to catch majority-class
        collapse WHILE training is running, since eval_loss alone was
        confirmed insufficient for this in Run 1 (converged/good eval_loss
        despite 100% Label-1 prediction).
        """
        model_ref = trainer_instance.model
        was_training = model_ref.training
        model_ref.eval()

        # FIX 7 (found during review; STRENGTHENED after v4 measured ~7s/window
        # despite the earlier disable+use_cache=True pattern):
        # gradient_checkpointing_enable() (Step 4, main()) sets
        # model.gradient_checkpointing=True INDEPENDENTLY of
        # model.train()/model.eval() -- .eval() does NOT turn it off.
        # model.generate() wants use_cache=True for KV-cache reuse, and
        # gradient_checkpointing=True + use_cache=True is a known bad
        # combo (HF often silently forces use_cache=False → correct but
        # O(n^2)-ish uncached decode).
        #
        # v4 evidence: even after PeftModel.gradient_checkpointing_disable()
        # + generate(use_cache=True), proxy stayed ~7s/window for only 64
        # new tokens. Root cause on PEFT+kbit stacks: disable on the
        # wrapper alone is not enough -- the BASE model's config.use_cache
        # (and often generation_config.use_cache) stays False from
        # training setup, so generate still runs uncached. Fix: disable
        # checkpointing on BOTH the Peft wrapper and the base model, force
        # use_cache=True on wrapper config + base config + generation_config,
        # then restore ALL of that in finally before training resumes.
        #
        # HARD CONSTRAINT (do not weaken): this block must NOT touch
        # prompt/target formatting or max_normal_transactions wiring --
        # see window_filtering.py module docstring (Transaction N ↔
        # tx_roles["N"] index-alignment guarantee). Proxy prompts still
        # pass the SAME args.max_normal_txns used by the collator.
        base_model = model_ref.get_base_model() if hasattr(model_ref, "get_base_model") else model_ref
        prev_use_cache = getattr(model_ref.config, "use_cache", True)
        prev_base_use_cache = getattr(base_model.config, "use_cache", True)
        prev_gen_use_cache = None
        if getattr(model_ref, "generation_config", None) is not None:
            prev_gen_use_cache = getattr(model_ref.generation_config, "use_cache", None)

        model_ref.gradient_checkpointing_disable()
        if base_model is not model_ref and hasattr(base_model, "gradient_checkpointing_disable"):
            base_model.gradient_checkpointing_disable()

        model_ref.config.use_cache = True
        base_model.config.use_cache = True
        if getattr(model_ref, "generation_config", None) is not None:
            model_ref.generation_config.use_cache = True

        # One-line canary so a future silent regression is visible in logs
        # without needing another multi-hour run to rediscover it.
        gc_flag = getattr(model_ref, "is_gradient_checkpointing", None)
        if gc_flag is None:
            gc_flag = getattr(base_model, "is_gradient_checkpointing", "unknown")
        print(
            f"  [FIX 7] proxy-gen cache state: "
            f"is_gradient_checkpointing={gc_flag}, "
            f"config.use_cache={model_ref.config.use_cache}, "
            f"base.config.use_cache={base_model.config.use_cache}"
        )

        n_correct = 0
        n_total = 0
        pred_dist = Counter()
        true_dist = Counter()
        correct_by_label = Counter()  # v7: per-class TP, for macro-F1
        n_invalid = 0
        invalid_window_details = []  # FIX (diagnostics gap): full raw text for every invalid window
        proxy_eval_start_time = time.time()

        try:
            with torch.no_grad():
                for w in fixed_proxy_windows:
                    # NEW this cycle: pass the SAME max_normal_transactions used during
                    # training, so the proxy eval's generation prompt matches what the
                    # model was actually trained on -- evaluating with a MISMATCHED
                    # (e.g. uncapped) prompt would be testing the model on out-of-
                    # distribution input shape, not a fair readout of its real learned behavior.
                    # Alignment: format_prompt → get_filtered_transactions(window_filtering)
                    # — same shared filter as target_format / data_collator. Do not fork.
                    # v17: proxy eval uses the BARE prompt (never the RAFT tier-3
                    # renderer). Generating on ~16k-token RAFT prompts with grad-
                    # checkpointing off + full KV-cache OOM-thrashes a 20GB card.
                    # This canary only needs a label-accuracy signal for checkpoint
                    # selection; the real tier comparison is eval_v17_tiers.py.
                    prompt = _format_prompt_bare(
                        w,
                        max_normal_transactions=args.max_normal_txns,
                        max_normal_attack=args.max_normal_txns_attack,
                        max_normal_benign=args.max_normal_txns_benign,
                    )
                    messages = [{"role": "user", "content": prompt}]
                    templated = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    enc = tokenizer(templated, return_tensors="pt", truncation=True, max_length=args.max_seq_length).to(model_ref.device)
                    gen_ids = model_ref.generate(
                        **enc,
                        max_new_tokens=args.proxy_eval_max_new_tokens,
                        do_sample=False,
                        use_cache=True,  # FIX 7: explicit; configs forced True above
                        pad_token_id=tokenizer.pad_token_id,
                        # Generation-time only. Defaults are now 1.0 / 0 (no penalty /
                        # no ngram ban) after v6 eval proved >1 penalty + ngram>0
                        # blocked the trained schema keys already present in the prompt.
                        repetition_penalty=args.proxy_eval_repetition_penalty,
                        no_repeat_ngram_size=args.proxy_eval_no_repeat_ngram_size,
                    )
                    gen_text = tokenizer.decode(gen_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

                    true_label = normalize_label(w.get("label"))
                    pred_label_raw = extract_label_from_partial_json(gen_text)
                    pred_label = None
                    if pred_label_raw is not None:
                        try:
                            pred_label = normalize_label(pred_label_raw)
                        except (ValueError, TypeError):
                            pred_label = None

                    true_dist[str(true_label)] += 1
                    is_this_window_invalid = pred_label is None
                    if is_this_window_invalid:
                        n_invalid += 1
                        pred_dist["<INVALID>"] += 1
                    else:
                        pred_dist[str(pred_label)] += 1
                        if pred_label == true_label:
                            n_correct += 1
                            correct_by_label[str(true_label)] += 1
                    n_total += 1

                    # FIX (this cycle, diagnostics gap): save the FULL raw
                    # generated text for every INVALID window, so a failure
                    # can actually be diagnosed later (e.g. "was this a
                    # benign truncation, or did generation produce
                    # something structurally wrong from the start?") rather
                    # than only knowing a COUNT of failures with no way to
                    # inspect what actually happened. Only invalid windows'
                    # full text is kept (not every window's) to keep
                    # proxy_eval_log.json small -- correct predictions
                    # don't need their raw text retained for debugging.
                    if is_this_window_invalid:
                        invalid_window_details.append({
                            "window_id": w.get("window_id"),
                            "true_label": str(true_label),
                            "generated_text": gen_text,
                            "generated_text_length_chars": len(gen_text),
                        })

                    del gen_ids, enc
        finally:
            # FIX 7: restore cache flags + re-enable gradient checkpointing
            # UNCONDITIONALLY before returning to training (required to fit
            # this project's real sequence lengths -- see Step 4).
            model_ref.config.use_cache = prev_use_cache
            base_model.config.use_cache = prev_base_use_cache
            if getattr(model_ref, "generation_config", None) is not None and prev_gen_use_cache is not None:
                model_ref.generation_config.use_cache = prev_gen_use_cache
            model_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model_ref.enable_input_require_grads()
            if was_training:
                model_ref.train()
            else:
                model_ref.eval()

        proxy_eval_elapsed = time.time() - proxy_eval_start_time
        gc.collect()
        torch.cuda.empty_cache()

        accuracy = n_correct / n_total if n_total > 0 else 0.0
        n_distinct_predictions = len([k for k in pred_dist.keys() if k != "<INVALID>"])

        # v7: macro-F1 over the classes present in the truth of this proxy set.
        # This is the metric to pick the final checkpoint by (eval_loss picks
        # "peak easy-class + JSON format" too early -- see v15 post-mortem).
        _per_label_f1 = {}
        for _lab, _tc in true_dist.items():
            _pc = pred_dist.get(_lab, 0)
            _cc = correct_by_label.get(_lab, 0)
            _prec = _cc / _pc if _pc else 0.0
            _rec = _cc / _tc if _tc else 0.0
            _per_label_f1[_lab] = (2 * _prec * _rec / (_prec + _rec)) if (_prec + _rec) else 0.0
        macro_f1 = (sum(_per_label_f1.values()) / len(_per_label_f1)) if _per_label_f1 else 0.0

        # Collapse heuristic (informational only, does NOT gate anything
        # automatically -- see Fix 4 discussion in module docstring for why):
        # if the model predicts the SAME single label for >=90% of this
        # small proxy set, that's the exact shape of the Run 1/Run 2 failure.
        most_common_pred, most_common_count = pred_dist.most_common(1)[0] if pred_dist else (None, 0)
        collapse_suspected = (n_total > 0) and (most_common_count / n_total >= 0.9)

        result = {
            "global_step": global_step,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_windows": n_total,
            "accuracy": accuracy,
            "macro_f1": macro_f1,            # v7: checkpoint-selection metric
            "per_label_f1": _per_label_f1,
            "n_invalid_json": n_invalid,
            "n_distinct_predictions": n_distinct_predictions,
            "pred_distribution": dict(pred_dist),
            "true_distribution": dict(true_dist),
            "collapse_suspected": collapse_suspected,
            "most_common_prediction": most_common_pred,
            "most_common_prediction_fraction": (most_common_count / n_total) if n_total > 0 else 0.0,
            "proxy_eval_elapsed_seconds": proxy_eval_elapsed,
            "proxy_eval_seconds_per_window": (proxy_eval_elapsed / n_total) if n_total > 0 else None,
            "invalid_window_details": invalid_window_details,  # FIX (diagnostics gap): raw text for every invalid window
        }
        proxy_eval_history.append(result)

        print_section(f"FIX 4: PROXY EVAL @ step {global_step}")
        print(f"  Label accuracy on {n_total} fixed val windows: {accuracy:.4f}")
        print(f"  Distinct predicted labels used: {n_distinct_predictions} (out of up to 9 possible)")
        print(f"  Prediction distribution: {dict(pred_dist)}")
        if invalid_window_details:
            print(f"  Invalid window details (for diagnosis -- see also proxy_eval_log.json):")
            for detail in invalid_window_details:
                preview = detail["generated_text"][:150].replace(chr(10), "\\n")
                print(f"    window_id={detail['window_id']} true_label={detail['true_label']} "
                      f"generated (first 150 chars)={preview!r}")
        print(f"  Invalid/unparseable generations: {n_invalid}/{n_total}")
        print(f"  Proxy eval wall time: {proxy_eval_elapsed:.1f}s total, "
              f"{result['proxy_eval_seconds_per_window']:.2f}s/window")
        # FIX 7 canary: if per-window generation time looks abnormally
        # high for a ~64-token budget, that's a direct signal the
        # gradient-checkpointing-disable/enable toggle around generation
        # isn't behaving as expected in this specific environment (e.g. a
        # library version where use_cache isn't being honored the way
        # assumed) -- surfaced here explicitly rather than just silently
        # eating the extra time every eval checkpoint.
        if result["proxy_eval_seconds_per_window"] is not None and result["proxy_eval_seconds_per_window"] > 5.0:
            print(
                f"  *** WARNING: proxy eval took {result['proxy_eval_seconds_per_window']:.2f}s/window "
                f"for only {args.proxy_eval_max_new_tokens} max_new_tokens -- this is slower than "
                f"expected for cached generation. This may indicate the gradient-checkpointing/"
                f"use_cache interaction (see FIX 7 comment in run_proxy_eval) isn't behaving as "
                f"expected in this environment. Consider reducing --proxy-eval-n-windows or "
                f"--proxy-eval-every-n-evals if this is meaningfully slowing down the overall run. ***"
            )
        if collapse_suspected:
            print(
                f"  *** COLLAPSE SUSPECTED: {most_common_count}/{n_total} predictions are all "
                f"'{most_common_pred}' (>= 90%%). This matches the majority-class-collapse "
                f"failure mode seen in Run 1/Run 2 -- inspect closely, consider stopping this "
                f"run early if this persists across multiple proxy evals in a row. ***"
            )

        with open(proxy_eval_log_path, "w", encoding="utf-8") as f:
            json.dump(proxy_eval_history, f, indent=2)

        run_diagnostics["latest_proxy_eval"] = result
        run_diagnostics["n_proxy_evals_run"] = len(proxy_eval_history)
        dump_run_diagnostics()

        return result

    class ProxyEvalAndStatsCallback(TrainerCallback):
        """FIX 4 + FIX 5/6: hooks into the Trainer's own eval cadence
        (on_evaluate fires exactly when TrainingArguments.eval_steps
        triggers a real eval pass) -- runs the generation-based proxy at
        the SAME cadence (or every N evals, per --proxy-eval-every-n-evals),
        and also dumps collator_stats + component loss logging on every
        regular logging step, so both FIX 4 and FIX 5/6 stay synchronized
        with the Trainer's own internal state rather than running on a
        separate, potentially-drifting schedule.
        """
        def __init__(self, trainer_ref_holder):
            self.eval_count = 0
            self.trainer_ref_holder = trainer_ref_holder

        def on_evaluate(self, args_, state, control, **kwargs):
            self.eval_count += 1
            if self.eval_count % max(1, args.proxy_eval_every_n_evals) == 0:
                trainer_instance = self.trainer_ref_holder["trainer"]
                if trainer_instance is not None:
                    run_proxy_eval(trainer_instance, state.global_step)

            # FIX 5/6: dump collator stats snapshot at every eval too, so
            # any per-example collator-level warnings accumulated so far
            # are visible at the same cadence as everything else.
            with open(collator_stats_path, "w", encoding="utf-8") as f:
                json.dump(collator_stats, f, indent=2, default=str)
            if collator_stats.get("label_weight_fallback_count", 0) > 0:
                print(
                    f"\n*** WARNING: collator_stats shows "
                    f"{collator_stats['label_weight_fallback_count']} example(s) hit a label-"
                    f"weight fallback (weight defaulted to 1.0 instead of the intended class "
                    f"weight) -- see {collator_stats_path} for examples. This should be rare/"
                    f"zero after Fix 1; investigate if this count is growing. ***\n"
                )
            if collator_stats.get("zero_label_tokens_found_count", 0) > 0:
                print(
                    f"\n*** WARNING: collator_stats shows "
                    f"{collator_stats['zero_label_tokens_found_count']} example(s) had ZERO "
                    f"label tokens found during tokenization (label span likely truncated or "
                    f"misaligned) -- see {collator_stats_path} for window_ids. These examples "
                    f"contribute NOTHING to the label-loss term. ***\n"
                )

        def on_log(self, args_, state, control, logs=None, **kwargs):
            # FIX 5/6 (patched after review -- see compute_loss's
            # accumulator comment for the root issue this fixes): surface
            # the two loss COMPONENTS (not just the combined loss HF logs
            # by default) at every logging_steps interval, so a human
            # watching training_log.txt can see IF one term is stuck/
            # degenerate while the combined loss still looks fine.
            #
            # IMPORTANT: this now reports the MEAN over all micro-batches
            # accumulated since the LAST on_log call, not just the final
            # micro-batch's value -- compute_loss is called once per
            # micro-batch (there are grad_accumulation_steps of these per
            # optimizer step, and logging_steps optimizer steps between
            # on_log calls), so a single overwritten scalar would have
            # reflected only 1 of potentially 160 (8 accum steps x 20
            # logging_steps) micro-batches -- misleadingly precise-looking
            # but not actually representative of the logged interval.
            trainer_instance = self.trainer_ref_holder["trainer"]
            if trainer_instance is not None and getattr(trainer_instance, "_combined_loss_accum_n", 0) > 0:
                mean_label_loss = (
                    trainer_instance._label_loss_accum / trainer_instance._label_loss_accum_n
                    if trainer_instance._label_loss_accum_n > 0 else None
                )
                mean_roles_loss = (
                    trainer_instance._roles_loss_accum / trainer_instance._roles_loss_accum_n
                    if trainer_instance._roles_loss_accum_n > 0 else None
                )
                mean_combined_loss = trainer_instance._combined_loss_accum / trainer_instance._combined_loss_accum_n

                # FIX (this cycle, readability): also track an EXPONENTIAL
                # MOVING AVERAGE (EMA) of each component alongside the raw
                # per-window mean. RAW label_loss is expected to be highly
                # volatile even when training is working correctly: it's
                # a weighted mean over only ~1-2 tokens per example
                # (Fix 2's label_token_mask span), and class weights
                # (Fix 1/class_weights.py) deliberately amplify rare-
                # class contributions -- so a single rare-class miss
                # inside a 160-microbatch logging window can swing the
                # raw mean by orders of magnitude even with 158 other
                # examples doing fine. This is an intrinsic property of
                # the design (small sample size x weight amplification),
                # NOT necessarily a sign of unstable training -- but it
                # makes the raw number hard to eyeball for a trend. The
                # EMA (alpha=0.1, i.e. ~10-interval effective window)
                # smooths this out for READABILITY only -- it does NOT
                # feed back into the actual loss/gradients in any way,
                # it's a display/logging-only computation.
                ema_alpha = 0.1
                if not hasattr(self, "_label_loss_ema"):
                    self._label_loss_ema = mean_label_loss
                    self._roles_loss_ema = mean_roles_loss
                    self._combined_loss_ema = mean_combined_loss
                else:
                    if mean_label_loss is not None:
                        self._label_loss_ema = (
                            ema_alpha * mean_label_loss + (1 - ema_alpha) * self._label_loss_ema
                            if self._label_loss_ema is not None else mean_label_loss
                        )
                    if mean_roles_loss is not None:
                        self._roles_loss_ema = (
                            ema_alpha * mean_roles_loss + (1 - ema_alpha) * self._roles_loss_ema
                            if self._roles_loss_ema is not None else mean_roles_loss
                        )
                    self._combined_loss_ema = ema_alpha * mean_combined_loss + (1 - ema_alpha) * self._combined_loss_ema

                print(
                    f"  [component losses @ step {state.global_step}, "
                    f"mean over {trainer_instance._combined_loss_accum_n} micro-batches since last log] "
                    f"label_loss={mean_label_loss} (ema={self._label_loss_ema}) "
                    f"roles_loss={mean_roles_loss} (ema={self._roles_loss_ema}) "
                    f"combined_loss={mean_combined_loss} (ema={self._combined_loss_ema})"
                )

                # FIX 5/6: also append to a running JSON history on disk,
                # so component-loss trends are inspectable/plottable after
                # the fact, not just visible transiently in the console/
                # training_log.txt text stream. Both raw and EMA values
                # are saved, so a plot can show either/both.
                component_loss_history.append({
                    "global_step": state.global_step,
                    "mean_label_loss": mean_label_loss,
                    "mean_roles_loss": mean_roles_loss,
                    "mean_combined_loss": mean_combined_loss,
                    "ema_label_loss": self._label_loss_ema,
                    "ema_roles_loss": self._roles_loss_ema,
                    "ema_combined_loss": self._combined_loss_ema,
                    "n_micro_batches": trainer_instance._combined_loss_accum_n,
                })
                with open(component_loss_log_path, "w", encoding="utf-8") as f:
                    json.dump(component_loss_history, f, indent=2)

                # Reset accumulators for the next logging window.
                trainer_instance._label_loss_accum = 0.0
                trainer_instance._label_loss_accum_n = 0
                trainer_instance._roles_loss_accum = 0.0
                trainer_instance._roles_loss_accum_n = 0
                trainer_instance._combined_loss_accum = 0.0
                trainer_instance._combined_loss_accum_n = 0

    trainer_ref_holder = {"trainer": None}  # populated after Trainer construction, used by the callback above

    # ---- Step 7: TrainingArguments with early stopping + checkpointing ----
    print_section("STEP 6: Configuring training run")

    n_train = len(train_dataset)
    steps_per_epoch = n_train // (args.batch_size * args.grad_accumulation_steps)
    est_seconds_per_step = 4.45  # from dry-run measurement, prior cycle
    est_seconds_per_epoch = steps_per_epoch * est_seconds_per_step
    est_total_seconds_ceiling = est_seconds_per_epoch * args.max_epochs
    print(f"Train examples: {n_train}")
    print(f"Estimated steps per epoch: {steps_per_epoch}")
    print(f"Estimated time per epoch: ~{est_seconds_per_epoch/60:.1f} minutes "
          f"(rough estimate from dry-run speed; logits_to_keep should make real speed "
          f"FASTER than this per-step, so treat this as a pessimistic upper bound)")
    print(f"Estimated time for the FULL {args.max_epochs}-epoch ceiling: "
          f"~{est_total_seconds_ceiling/3600:.1f} hours "
          f"(early stopping will likely finish well before this ceiling is reached)")

    run_diagnostics["n_train_examples"] = n_train
    run_diagnostics["estimated_steps_per_epoch"] = steps_per_epoch
    dump_run_diagnostics()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.max_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accumulation_steps,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,  # NEW this cycle -- see --warmup-ratio's help text
        lr_scheduler_type=args.lr_scheduler_type,  # v7: cosine decay to ~0 (anti-overfit)
        max_grad_norm=args.max_grad_norm,  # NEW this cycle, made EXPLICIT -- see --max-grad-norm's help text
        logging_steps=20,
        logging_dir=f"{args.output_dir}/logs",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        per_device_eval_batch_size=(args.eval_batch_size if args.eval_batch_size is not None else args.batch_size),
        report_to=[],
        bf16=True,
        seed=args.seed,
        remove_unused_columns=False,  # FIX 2: needed so our extra batch keys
                                       # (weights, label_token_mask,
                                       # _label_class_weight_per_example)
                                       # survive Trainer's default column
                                       # pruning, which otherwise assumes a
                                       # HF datasets.Dataset schema.
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=final_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience),
            ProxyEvalAndStatsCallback(trainer_ref_holder),
        ],
    )
    trainer_ref_holder["trainer"] = trainer

    print(f"Max epochs (ceiling): {args.max_epochs}")
    print(f"Early stopping patience: {args.early_stopping_patience} eval checkpoints without improvement")
    print(f"Eval/save every {args.eval_steps} steps")
    print(f"Checkpoints kept: last {args.save_total_limit} + best-by-val-loss")
    print(f"Label-loss alpha (FIX 2): {args.label_loss_alpha}")
    print(f"Proxy eval (FIX 4): every {args.proxy_eval_every_n_evals} eval checkpoint(s), "
          f"{args.proxy_eval_n_windows} fixed val windows, {args.proxy_eval_max_new_tokens} max new tokens")

    run_diagnostics["status"] = "training"
    dump_run_diagnostics()

    # ---- Resolve --resume-from-checkpoint (supports 'auto' or an explicit path) ----
    resume_checkpoint_path = None
    if args.resume_from_checkpoint is not None:
        if args.resume_from_checkpoint.lower() == "auto":
            import re
            candidates = []
            if os.path.isdir(args.output_dir):
                for name in os.listdir(args.output_dir):
                    m = re.match(r"^checkpoint-(\d+)$", name)
                    if m and os.path.isdir(os.path.join(args.output_dir, name)):
                        candidates.append((int(m.group(1)), os.path.join(args.output_dir, name)))
            if candidates:
                candidates.sort(key=lambda x: x[0])
                resume_checkpoint_path = candidates[-1][1]
                print(f"\n--resume-from-checkpoint auto: found {len(candidates)} checkpoint(s) in "
                      f"{args.output_dir}, resuming from the latest: {resume_checkpoint_path} "
                      f"(step {candidates[-1][0]})")
            else:
                print(f"\n--resume-from-checkpoint auto: NO checkpoints found in {args.output_dir} -- "
                      f"starting fresh from step 0.")
        else:
            resume_checkpoint_path = args.resume_from_checkpoint
            if not os.path.isdir(resume_checkpoint_path):
                print(f"\n*** WARNING: --resume-from-checkpoint path {resume_checkpoint_path!r} "
                      f"does not exist as a directory. trainer.train() will likely error. ***")
        run_diagnostics["resume_from_checkpoint"] = resume_checkpoint_path
        dump_run_diagnostics()

    # ---- Step 8: train, with OOM-safe handling ----
    print_section("STEP 7: Training (full scale)")

    # FIX (this cycle, OOM safety): wrap trainer.train() in a try/except
    # for torch.cuda.OutOfMemoryError (and a broader RuntimeError check,
    # since some OOM conditions surface as a generic RuntimeError with
    # "CUDA out of memory" in the message rather than the specific
    # OutOfMemoryError subclass, depending on the exact torch/CUDA
    # version). On catch: dump clear diagnostics, best-effort save the
    # in-memory adapter state, print recovery instructions, and exit
    # cleanly -- this process must NOT attempt to keep training after an
    # OOM, since the CUDA context may be left in a degraded state. The
    # safe recovery path is always a FRESH process invocation with
    # --resume-from-checkpoint auto, which picks up from the last REAL
    # (fully-saved, verified-consistent) HF checkpoint on disk.
    try:
        train_result = trainer.train(resume_from_checkpoint=resume_checkpoint_path)
        print(f"\nTraining finished. Final train loss: {train_result.training_loss:.4f}")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        error_str = str(e)
        is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in error_str.lower()
        if not is_oom:
            run_diagnostics["status"] = "crashed_non_oom"
            run_diagnostics["error"] = error_str
            dump_run_diagnostics()
            raise

        last_step = trainer.state.global_step if hasattr(trainer, "state") else None
        print_section("*** OOM DURING TRAINING ***")
        print(f"torch.cuda.OutOfMemoryError (or an equivalent RuntimeError) was caught during "
              f"trainer.train(). Last known global_step: {last_step}")
        print(f"Error message: {error_str}")

        run_diagnostics["status"] = "oom_crashed"
        run_diagnostics["oom_last_global_step"] = last_step
        run_diagnostics["oom_error_message"] = error_str
        run_diagnostics["oom_crashed_at"] = datetime.datetime.now().isoformat()
        dump_run_diagnostics()

        try:
            oom_recovery_dir = f"{args.output_dir}_oom_recovery_adapter"
            trainer.save_model(oom_recovery_dir)
            tokenizer.save_pretrained(oom_recovery_dir)
            print(f"Best-effort adapter snapshot saved to {oom_recovery_dir} "
                  f"(bonus safety net -- prefer resuming via --resume-from-checkpoint auto, "
                  f"which uses HF's own verified checkpoint-N directories under {args.output_dir}).")
            run_diagnostics["oom_best_effort_save_path"] = oom_recovery_dir
            run_diagnostics["oom_best_effort_save_succeeded"] = True
        except Exception as save_error:
            print(f"Best-effort adapter save ALSO failed (not unexpected after an OOM): {save_error}")
            print(f"This does NOT affect your real recovery path -- HF's checkpoint-N directories "
                  f"under {args.output_dir} (saved every {args.eval_steps} steps) are unaffected.")
            run_diagnostics["oom_best_effort_save_succeeded"] = False
            run_diagnostics["oom_best_effort_save_error"] = str(save_error)
        dump_run_diagnostics()

        print_section("RECOVERY INSTRUCTIONS")
        print(f"To resume training from the last real checkpoint, re-run this exact same command "
              f"in a FRESH process (do not try to continue in this one), adding:")
        print(f"  --resume-from-checkpoint auto")
        print(f"This will automatically find and resume from the latest checkpoint-N directory "
              f"under {args.output_dir}.")

        sys.exit(1)

    # FIX (this cycle): the FINAL eval, after training completes, uses the
    # FULL val set (val_dataset_full), NOT the stratified subset used for
    # cheap during-training monitoring -- see --eval-subset-size's help
    # text. This ensures the reported final eval_loss reflects the true,
    # full val distribution, not the cost-saving subset. This one full-
    # val-set eval pass (~61 min, per the observed real-run measurement)
    # is an acceptable one-time cost at the END of training, unlike
    # paying it at every one of ~dozens of checkpoints during training.
    print(f"\nRunning FINAL evaluation on the FULL val set ({len(val_windows)} windows, "
          f"not the {len(val_windows_for_training_eval)}-window during-training subset) -- "
          f"this may take a while (a real run measured ~61 minutes for a full-val-set pass).")

    # FIX (this cycle, OOM safety): training has ALREADY SUCCEEDED at this
    # point -- the adapter just hasn't been saved to its FINAL named
    # directory yet (that happens in Step 9, right after this). An OOM
    # during this full-val-set eval pass should NOT be allowed to throw
    # away a completed, successful training run just because the LAST
    # step (a nice-to-have full-val metric) failed. Catch it, save the
    # adapter immediately as a priority (moving Step 9's save logic
    # earlier, into this except block, as a fallback), and report a
    # missing/estimated eval_loss rather than crashing with nothing saved.
    try:
        eval_result = trainer.evaluate(eval_dataset=val_dataset_full)
        print(f"Final eval loss (full val set): {eval_result.get('eval_loss', 'N/A')}")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        error_str = str(e)
        is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in error_str.lower()
        if not is_oom:
            raise
        print_section("*** OOM DURING FINAL FULL-VAL-SET EVALUATION ***")
        print(f"Training itself already completed successfully -- only this final full-val-set "
              f"metric computation failed. Saving the adapter NOW (moved up from Step 9) so "
              f"training progress is not lost, then skipping the full-val eval_loss report.")
        print(f"Error message: {error_str}")
        run_diagnostics["final_eval_oom"] = True
        run_diagnostics["final_eval_oom_error"] = error_str
        dump_run_diagnostics()

        # Save the adapter immediately as a priority -- don't let a
        # failed metric computation risk losing a successfully-trained
        # model. Step 9 below will attempt to save again (harmless,
        # idempotent overwrite) if this succeeds.
        emergency_adapter_dir = f"{args.output_dir}_final_adapter"
        trainer.save_model(emergency_adapter_dir)
        tokenizer.save_pretrained(emergency_adapter_dir)
        print(f"Adapter saved to {emergency_adapter_dir} despite the final-eval OOM. "
              f"You can run evaluate_model.py against this adapter directly -- the missing "
              f"full-val-set eval_loss from this training script is informational only and "
              f"does not block using the trained model.")

        # eval_result is used below for logging/diagnostics only (not for
        # any control-flow decision, since load_best_model_at_end=True
        # already selected the best checkpoint DURING training, before
        # this final eval ever ran) -- safe to substitute a placeholder.
        eval_result = {"eval_loss": None}

    run_diagnostics["status"] = "training_complete"
    run_diagnostics["final_train_loss"] = train_result.training_loss
    run_diagnostics["final_eval_loss"] = eval_result.get("eval_loss")
    dump_run_diagnostics()

    # ---- Step 9: save final adapter (best-by-val-loss, since load_best_model_at_end=True) ----
    print_section("STEP 8: Saving final adapter (best checkpoint by val loss)")
    final_adapter_dir = f"{args.output_dir}_final_adapter"
    trainer.save_model(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    print(f"Best adapter + tokenizer saved to {final_adapter_dir}")

    # FIX 4: one final proxy eval on the (now best-loaded, per
    # load_best_model_at_end=True) model, so the LAST entry in
    # proxy_eval_log.json corresponds to the actual checkpoint being saved,
    # not just whatever the model's state happened to be at the final
    # training step (which may differ if early stopping reloaded an
    # earlier checkpoint).
    print_section("STEP 8b: FIX 4 -- final proxy eval on the saved (best) checkpoint")
    final_proxy_result = run_proxy_eval(trainer, trainer.state.global_step)
    print(f"Final proxy eval accuracy on saved checkpoint: {final_proxy_result['accuracy']:.4f}")
    if final_proxy_result["collapse_suspected"]:
        print(
            "\n*** WARNING: the FINAL saved checkpoint still shows suspected majority-class "
            "collapse on the proxy set. Strongly recommend inspecting proxy_eval_log.json's "
            "full history before running the full evaluate_model.py pass, and considering "
            "whether --label-loss-alpha needs to be increased further, before committing more "
            "GPU time to a full test-set evaluation of a likely-collapsed model. ***\n"
        )

    # ---- Step 10: full merge (ONCE, at the end) ----
    print_section("STEP 9: Merging LoRA adapter into base model (full standalone model)")
    print(
        "This is done ONCE, after training completes -- NOT at every checkpoint. "
        "NOTE (carried forward from prior review): this project has DIRECTLY VERIFIED that "
        "merge_and_unload()'s saved output can be unreliable on 4-bit models (produced "
        "completely different, broken output vs base+adapter loaded fresh). The merged "
        "directory saved here should NOT be used for evaluation -- evaluate_model.py "
        "correctly loads base model + adapter directly instead, per that verified finding. "
        "This merge step is kept only for a standalone-deployable artifact, not for evaluation."
    )
    try:
        merged_model = model.merge_and_unload()
        merged_dir = f"{args.output_dir}_merged_final"
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Full merged model saved to {merged_dir} (see warning above -- do not use this "
              f"directory for evaluation; use {final_adapter_dir} + base model instead).")
    except torch.cuda.OutOfMemoryError:
        print(
            "\nOOM during merge. The adapter-only checkpoint at "
            f"{final_adapter_dir} is still safe and usable (load base model + "
            "adapter separately at inference time via PeftModel.from_pretrained). "
            "To get a full merged model, free GPU memory (restart the process) and "
            "run a separate merge-only script loading the saved adapter fresh."
        )

    run_diagnostics["status"] = "done"
    run_diagnostics["final_proxy_eval_accuracy"] = final_proxy_result["accuracy"]
    run_diagnostics["final_proxy_eval_collapse_suspected"] = final_proxy_result["collapse_suspected"]
    run_diagnostics["final_collator_stats"] = collator_stats
    dump_run_diagnostics()
    with open(collator_stats_path, "w", encoding="utf-8") as f:
        json.dump(collator_stats, f, indent=2, default=str)

    print_section("DONE")
    print(f"Final train loss: {train_result.training_loss:.4f}")
    print(f"Final eval loss: {eval_result.get('eval_loss', 'N/A')}")
    print(f"Final proxy-eval label accuracy (on saved checkpoint): {final_proxy_result['accuracy']:.4f}")
    print(f"Adapter checkpoint: {final_adapter_dir}")
    print(f"\nDiagnostics files for post-mortem / sanity-check review:")
    print(f"  {weight_diag_path}")
    print(f"  {run_diagnostics_path}")
    print(f"  {proxy_eval_log_path}")
    print(f"  {collator_stats_path}")


if __name__ == "__main__":
    main()