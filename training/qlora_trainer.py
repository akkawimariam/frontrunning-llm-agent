#!/usr/bin/env python3
"""qlora_trainer.py
======================
QLoRA fine-tuning of the classifier. The reported run uses the arguments of configs/training.yaml, passed by
training/train_qlora.py.

  - Role-stripped input (prompt_format.py) and a target that includes tx_roles (target_format.py).
  - Class-weighted loss (class_weights.py + WeightedWindowDataCollator) for the label imbalance between windows and for
    the tx_roles tag imbalance within windows ("normal" dominates).
  - Two-term loss: the label span (1-2 tokens) and the role/structure span are separate terms, combined with
    --label-loss-alpha (training/loss.py). In a single average over about 150-200 scored tokens the label would have
    almost no influence on the gradient.
  - Early stopping on VALIDATION LOSS, with an epoch ceiling as a safety bound.
  - A generation-based label-accuracy proxy on a small, fixed, stratified subset of validation windows
    (--proxy-eval-every-n-evals, --proxy-eval-n-windows). It shows a collapse to one class during training, which the
    validation loss alone can hide. It is logged but does not stop the run.
  - Adapter-only checkpoints: the last few and the best by validation loss.

Files written to --output-dir:
  - training_log.txt         copy of everything printed
  - run_diagnostics.json     overall run state, updated periodically, so a stopped run leaves its last known state
  - proxy_eval_log.json      history of the generation-based proxy
  - class weights and counts, collator counters (label-weight fallbacks, examples without label tokens), and the
    history of the label, role and combined loss

Usage:
    python training/train_qlora.py            (final configuration)
    python training/qlora_trainer.py --train-file TRAIN.json --val-file VAL.json --output-dir DIR \
        --label-loss-alpha 0.35 --use-flash-attention-2"""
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
                         help="Maximum sequence length in tokens. 17,920 tokens fit on a 20 GB GPU (RTX A4500) "
                              "with FlashAttention 2 and logits_to_keep, with about 2.6 GB to spare, and cover "
                              "the longest windows (about 17,520 tokens).")
    parser.add_argument("--output-dir", default="full_scale_output")
    parser.add_argument("--max-epochs", type=int, default=15,
                         help="Safety ceiling -- early stopping should trigger well before this in practice.")
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                         help="Stop if val loss hasn't improved for this many consecutive eval checkpoints.")
    parser.add_argument("--eval-steps", type=int, default=500,
                         help="Run eval (and check early stopping) every N training steps. A pass over the full "
                              "validation set takes about an hour on one RTX A4500, so this is combined with "
                              "--eval-subset-size.")
    parser.add_argument("--eval-subset-size", type=int, default=300,
                         help="Size of a FIXED, STRATIFIED subset of the validation set used for eval DURING "
                              "training, which keeps the eval_loss tracking affordable. The FULL validation set "
                              "is still used for the FINAL trainer.evaluate() call after training (see Step 8). "
                              "Set to 0 or a value >= the full validation set size to use the full set at every "
                              "checkpoint.")
    parser.add_argument("--save-total-limit", type=int, default=3,
                         help="Keep at most this many checkpoints on disk (oldest deleted first), "
                              "PLUS the best-by-val-loss checkpoint is always kept regardless of age.")
    parser.add_argument("--lr", type=float, default=8e-5,
                         help="Learning rate. The reported run uses 2e-5 (configs/training.yaml). Too high a rate "
                              "shows as a worsening eval_loss with large grad_norm spikes and garbled "
                              "generations; see also --warmup-ratio and --max-grad-norm.")
    parser.add_argument("--lr-scheduler-type", type=str, default="linear",
                        help="Learning-rate schedule: 'linear' (default) or 'cosine' (decay to ~0, used in the "
                             "reported run).")
    parser.add_argument("--raft-store", type=str, default=None,
                        help="Path to a TRAIN windows JSON file for neighbour-based retrieval. When set, prompts "
                             "are rendered by raft_format_prompt (retrieved context at each row's "
                             "window['raft_tier']). Rows need 'raft_neighbours'/'raft_tier'. Not used in the "
                             "reported run (see --raft-routed).")
    parser.add_argument("--raft-routed", action="store_true", default=False,
                        help="Use format_prompt_routed (router.py on the window's own transactions, one knowledge "
                             "base, no neighbour search) instead of raft_format_prompt. Rows need 'raft_tier' "
                             "only. Takes priority over --raft-store if both are passed. Used in the reported "
                             "run.")
    parser.add_argument("--raft-routed-store", type=str, default=None,
                        help="TRAIN windows JSON to draw the tier-3 worked examples from (see "
                             "prompt_builder.pick_worked_examples). Only used with --raft-routed. Should be the "
                             "SAME training split as --train-file (never val/test, to avoid showing the model its "
                             "own eval answers as examples). Omit to render tier 3 without worked examples "
                             "(heuristics+weights+MI only).")
    parser.add_argument("--warmup-ratio", type=float, default=0.03,
                         help="Fraction of the total training steps used to ramp the learning rate up linearly "
                              "from 0 to --lr, before the decay schedule takes over. Warm-up avoids full-strength "
                              "updates while the LoRA weights are freshly initialised and Adam's moment estimates "
                              "have not yet stabilised.")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                         help="Gradient clipping threshold (the Hugging Face default is 1.0). A tighter value "
                              "limits the cumulative effect of repeated large updates.")
    parser.add_argument("--max-normal-txns", type=int, default=None,
                         help="Global cap: same max_normal for EVERY window label (including benign). Prefer "
                              "--max-normal-txns-attack + --max-normal-txns-benign (benign windows are ALL "
                              "normals, so a global 0 would empty them). If the split flags are set, this one is "
                              "ignored. Default None = no cap. The capping policy used in training MUST also be "
                              "passed to evaluate_model.py.")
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
                         help="Strength of the tx_roles and label class weights (see class_weights.py). 0.5 = "
                              "inverse square root of the frequency; 1.0 = full inverse frequency. The share of "
                              "the label term in the loss is set by --label-loss-alpha.")
    parser.add_argument(
        "--label-weight-boost",
        action="append",
        default=None,
        metavar="LABEL:MULT",
        help="Optional boost ON TOP of the inverse-frequency label weights. Repeatable. Format LABEL:MULT (e.g. "
             "--label-weight-boost benign:0.6). Only the named label's weight is multiplied; the other labels "
             "keep their weights (no re-normalization).",
    )
    parser.add_argument("--label-loss-alpha", type=float, default=0.15,
                         help="Mixing coefficient of the two-term loss: loss = alpha * label_loss + (1 - alpha) * "
                              "roles_and_structure_loss. label_loss is computed ONLY over the tokens of the label "
                              "value (weighted by class_weights.compute_label_weights); roles_and_structure_loss "
                              "covers all other scored tokens (hash fields, tx_roles, JSON structure; weighted by "
                              "class_weights.compute_tx_role_weights). This gives the label a FIXED share of the "
                              "gradient, independent of the number of tx_roles entries of a window. label_loss "
                              "averages over only 1-2 tokens per example, so a high alpha makes the gradient more "
                              "volatile. The reported run uses 0.35.")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=None,
                         help="Batch size for eval passes, SEPARATE from --batch-size (train). Eval has no "
                              "backward pass and no optimizer state, so it can often use a larger batch, but "
                              "logits_to_keep is set to the LARGEST scored region in a batch (see "
                              "WeightedLossTrainer.compute_loss), so one long sequence raises the cost of the "
                              "whole batch. Default None = --batch-size. Check the GPU headroom before increasing "
                              "it: running out of memory during eval stops the whole run.")
    parser.add_argument("--grad-accumulation-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                         help="Path to a checkpoint directory to resume training from, or 'auto' for the LATEST "
                              "checkpoint in --output-dir. The Trainer saves the full training state (optimizer, "
                              "scheduler, RNG, global_step) at every save_steps interval (== --eval-steps), so "
                              "training continues exactly where it stopped. After an out-of-memory error, always "
                              "resume in a FRESH process (see the handling around trainer.train() below). Omit "
                              "for a fresh run.")
    parser.add_argument("--warm-start-adapter", type=str, default=None,
                         help="Path to a trained LoRA adapter directory whose WEIGHTS are loaded as this run's "
                              "starting point, WITHOUT its optimizer/scheduler state. Use this (not --resume- "
                              "from-checkpoint) for a continuation with a different --max-epochs or "
                              "configuration: resuming reuses the checkpoint's scheduler state in a schedule of a "
                              "different length, which gives a discontinuous learning rate. Set only one of the "
                              "two. Not used in the reported run.")
    parser.add_argument("--use-flash-attention-2", action="store_true", default=False,
                         help="Load the model with attn_implementation='flash_attention_2' instead of the default "
                              "SDPA attention. Needed for long windows: with standard attention a 20 GB GPU "
                              "reaches its limit at about 6,144 tokens, even with gradient checkpointing.")
    parser.add_argument("--proxy-eval-n-windows", type=int, default=40,
                         help="Number of validation windows for a REAL generation pass during training, to "
                              "compute a label-accuracy proxy. Kept small: it is NOT a substitute for "
                              "evaluate_model.py, only a check for a collapse to one class, which eval_loss alone "
                              "can hide.")
    parser.add_argument("--proxy-eval-every-n-evals", type=int, default=2,
                         help="Run the generation-based proxy every N eval checkpoints. One proxy pass takes "
                              "about 5 minutes.")
    parser.add_argument("--proxy-eval-max-new-tokens", type=int, default=256,
                         help="Generation budget of the proxy eval. 256 tokens reach past the explanation into "
                              "tx_roles, far below the 1024 of evaluate_model.py. The label is near the start of "
                              "the JSON, so the label proxy still works if the generation is truncated.")
    parser.add_argument("--proxy-eval-repetition-penalty", type=float, default=1.0,
                         help="Default 1.0 (disabled). Generation-time only, no effect on the training loss. "
                              "Values > 1.0 disturb the JSON output, because the prompt already contains the "
                              "schema keys. Keep aligned with evaluate_model.py.")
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

    # Machine-readable diagnostics files, updated periodically during the run, so that a stopped process leaves
    # its last known state on disk.
    run_diagnostics_path = os.path.join(args.output_dir, "run_diagnostics.json")
    proxy_eval_log_path = os.path.join(args.output_dir, "proxy_eval_log.json")
    collator_stats_path = os.path.join(args.output_dir, "collator_stats_snapshot.json")
    component_loss_log_path = os.path.join(args.output_dir, "component_loss_log.json")
    component_loss_history = []  # running history of mean label/roles/combined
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
    print(f"  {proxy_eval_log_path} (generation-based label-accuracy proxy history)")
    print(f"  {collator_stats_path} (collator-level per-example warning counters)")
    print(f"  {component_loss_log_path} (label_loss vs roles_loss vs combined_loss history)")

    run_diagnostics = {
        "run_started_at": datetime.datetime.now().isoformat(),
        "args": vars(args),
        "status": "starting",
    }

    def dump_run_diagnostics():
        """Called periodically so that this file reflects the latest state, even if the process is stopped later."""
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
        print(f"[RAFT] prompts rendered via raft_format_prompt, store={args.raft_store}")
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
    print_section("STEP 2: Computing class weights (inverse-sqrt frequency) + diagnostics dump")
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

    # Diagnostics report (raw vs normalized key counts, per-label/tag counts and weights, and a WARNING field if
    # raw labels had inconsistent keys), written to disk BEFORE training starts so that the weights can be checked.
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

    # prepare_model_for_kbit_training() does not enable gradient checkpointing by itself; it is enabled
    # explicitly below, right after LoRA is attached.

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

    # Explicitly enable gradient checkpointing (see the note above).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.warm_start_adapter:
        # Load previously trained weights as this run's starting point, WITHOUT the optimizer/scheduler state: those are
        # built below from this run's own TrainingArguments. --resume-from-checkpoint instead reuses the checkpoint's
        # scheduler state, which distorts the LR curve if the schedule length differs.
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
        """Dataset over the raw windows:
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
        """Yields INDIVIDUAL indices (not whole batches) in an order such that consecutive indices are similarly sized.

        With --batch-size=1 each "chunk" is a single example, so the length grouping has no effect within an optimizer
        step; it matters only for larger batch sizes."""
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

    # Build a STRATIFIED subset of val_windows as the eval_dataset DURING training, separate from the full
    # validation set used for the final evaluation (a full pass takes about an hour; see --eval-subset-size).
    # Round-robin across normalized labels, as for the proxy-eval subset below: taking the first N rows could give
    # a skewed subset if the file is sorted by label, and thus an unreliable signal for early stopping.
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

    # Shared, mutable stats dict passed to the collator: the per-example counters (label-weight fallbacks, examples
    # without label tokens) accumulate DURING training and are written to disk periodically.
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
    print("WeightedWindowDataCollator ready -- label span tracked via a separate "
          "label_token_mask (used for its own loss term), tx_roles/structure spans use "
          "the shared per-token `weights` tensor. collator_stats dict wired in for "
          "live per-example diagnostic counters.")
    if args.max_normal_txns_attack is not None:
        print(
            f"LABEL-CONDITIONAL normal-txn capping ACTIVE -- "
            f"attack labels 0-7: max_normal={args.max_normal_txns_attack}; "
            f"benign: max_normal={args.max_normal_txns_benign} "
            f"(resolved in window_filtering.resolve_max_normal; prompt+target share it)."
        )
    elif args.max_normal_txns is not None:
        print(f"Normal-transaction capping ACTIVE, max_normal_txns="
              f"{args.max_normal_txns} -- windows with more than this many normal/untagged "
              f"transactions will have the excess trimmed (all labeled transactions always kept).")

    # ---- Step 6: custom Trainer applying two-term weighted loss AND logits_to_keep ----
    class WeightedLossTrainer(Trainer):
        """Overrides two Trainer methods:

        _get_train_sampler: uses LengthGroupedIndexSampler instead of the default RandomSampler, so that batches contain
        similarly sized examples (no effect at batch_size=1).

        compute_loss: computes the label-span loss and the role/structure-span loss as TWO SEPARATE terms:

            label_loss = weighted_mean(per_token_loss, over tokens where label_token_mask==1, weighted by this
                         example's label_weights[label])
            roles_loss = weighted_mean(per_token_loss, over all OTHER scored tokens, weighted by the per-token
                         `weights` tensor, i.e. tx_roles tag weights + 1.0 for JSON structure/hash fields)
            loss = label_loss_alpha * label_loss + (1 - label_loss_alpha) * roles_loss

        The label term thus contributes a FIXED proportion of the loss, however many other scored tokens a window has.

        `logits_to_keep` restricts the logits and the loss to the SCORED (non-masked) suffix of each sequence. This is
        needed to fit long sequences on a 20 GB GPU: a 13,312-token sequence runs out of memory without it.

        With batch size > 1, logits_to_keep requires the collator's LEFT-PADDING (see data_collator.py)."""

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
                    "Expected 'label_token_mask' key in batch (emitted by "
                    "WeightedWindowDataCollator in data_collator.py) but it was missing."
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

            # Accumulate the loss components for logging. compute_loss is called once per MICRO-batch, while on_log fires once
            # per `logging_steps` OPTIMIZER steps, so sums and counts are kept here; on_log (below) computes the mean over the
            # interval and resets them to zero.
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

    # Wrap the collator so that every batch ALSO carries a per-example label-class-weight tensor, taken from
    # tokenize_mask_and_weight's _debug_label_weight_applied field. Kept as a thin wrapper because only the
    # training loop needs it.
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

    # ---- Step 6b: periodic generation-based proxy eval callback ----
    # The proxy subset is stratified: one window per label in turn (in normalized-label order) up to
    # proxy_eval_n_windows. Taking the first N validation windows could give a subset dominated by one label if the
    # file is sorted by label, and the proxy exists precisely to detect a collapse to one class.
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
    print(f"\nFixed, stratified proxy-eval subset "
          f"selected: {len(fixed_proxy_windows)} val windows, STRATIFIED round-robin across labels "
          f"(not a naive positional slice, to avoid a skewed/unrepresentative canary subset). "
          f"Same subset every eval checkpoint, so proxy accuracy changes reflect real model "
          f"changes, not sampling noise.")
    print(f"Proxy subset label distribution: {dict(proxy_subset_label_dist)}")
    run_diagnostics["proxy_subset_label_dist"] = dict(proxy_subset_label_dist)
    run_diagnostics["proxy_subset_n_windows"] = len(fixed_proxy_windows)
    dump_run_diagnostics()

    def extract_label_from_partial_json(generated_text):
        """Lenient extraction of the 'label' field from a possibly truncated generation (the proxy uses a SMALL
        max_new_tokens budget, so the JSON may not be closed). Tries a strict JSON parse first, then scans for '"label":'
        followed by a value. The schema emits the label first (target_format.py), so a short budget nearly always
        captures it."""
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
        """Generates (not just forward-passes) on a small fixed validation subset and computes the label accuracy and
        the per-class prediction distribution. Shows a collapse to one class WHILE training is running, which
        eval_loss alone can hide."""
        model_ref = trainer_instance.model
        was_training = model_ref.training
        model_ref.eval()

        # gradient_checkpointing_enable() (Step 4) sets model.gradient_checkpointing=True independently of
        # model.train()/model.eval(), and gradient checkpointing forces use_cache=False, which makes generation very
        # slow. Disabling it on the Peft wrapper alone is not enough, because the BASE model's config.use_cache (and
        # often generation_config.use_cache) stays False. Therefore: disable checkpointing on BOTH the Peft wrapper
        # and the base model, set use_cache=True on the wrapper config, the base config and generation_config, and
        # restore ALL of it in `finally` before training resumes.
        #
        # This block must NOT touch the prompt/target formatting or the max_normal_transactions wiring (see
        # window_filtering.py: "Transaction N" and tx_roles["N"] must match). Proxy prompts use the SAME
        # args.max_normal_txns as the collator.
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

        # Print the cache state once, so that a slow uncached generation is visible in the logs.
        gc_flag = getattr(model_ref, "is_gradient_checkpointing", None)
        if gc_flag is None:
            gc_flag = getattr(base_model, "is_gradient_checkpointing", "unknown")
        print(
            f"  proxy-gen cache state: "
            f"is_gradient_checkpointing={gc_flag}, "
            f"config.use_cache={model_ref.config.use_cache}, "
            f"base.config.use_cache={base_model.config.use_cache}"
        )

        n_correct = 0
        n_total = 0
        pred_dist = Counter()
        true_dist = Counter()
        correct_by_label = Counter()  # per-class TP, for macro-F1
        n_invalid = 0
        invalid_window_details = []  # full raw text for every invalid window
        proxy_eval_start_time = time.time()

        try:
            with torch.no_grad():
                for w in fixed_proxy_windows:
                    # Same max_normal_transactions as in training, so that the generation prompt matches the input the model is
                    # trained on (format_prompt -> window_filtering.get_filtered_transactions, the filter shared with
                    # target_format and data_collator). The proxy uses the BARE prompt (no retrieved knowledge): generating on
                    # tier-3 prompts of about 16k tokens without gradient checkpointing and with a full KV cache exceeds
                    # 20 GB of GPU memory, and the proxy only needs a label-accuracy signal. The tiers are compared by
                    # evaluation/evaluate_model.py.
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
                        use_cache=True,  # explicit; configs set to True above
                        pad_token_id=tokenizer.pad_token_id,
                        # Generation-time only. Defaults are 1.0 / 0 (no penalty, no ngram ban): a penalty > 1 or an
                        # ngram ban blocks the schema keys, which already appear in the prompt.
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

                    # Save the FULL generated text of every INVALID window, so that the cause can be diagnosed (e.g. a
                    # truncation or a wrong structure). Correct predictions are not stored, to keep proxy_eval_log.json
                    # small.
                    if is_this_window_invalid:
                        invalid_window_details.append({
                            "window_id": w.get("window_id"),
                            "true_label": str(true_label),
                            "generated_text": gen_text,
                            "generated_text_length_chars": len(gen_text),
                        })

                    del gen_ids, enc
        finally:
            # Restore the cache flags and re-enable gradient checkpointing UNCONDITIONALLY before returning to
            # training (required to fit long sequences; see Step 4).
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

        # macro-F1 over the classes present in this proxy set.
        _per_label_f1 = {}
        for _lab, _tc in true_dist.items():
            _pc = pred_dist.get(_lab, 0)
            _cc = correct_by_label.get(_lab, 0)
            _prec = _cc / _pc if _pc else 0.0
            _rec = _cc / _tc if _tc else 0.0
            _per_label_f1[_lab] = (2 * _prec * _rec / (_prec + _rec)) if (_prec + _rec) else 0.0
        macro_f1 = (sum(_per_label_f1.values()) / len(_per_label_f1)) if _per_label_f1 else 0.0

        # Collapse check (informational only, does NOT stop the run): the model predicts the SAME single label
        # for >=90% of this small proxy set.
        most_common_pred, most_common_count = pred_dist.most_common(1)[0] if pred_dist else (None, 0)
        collapse_suspected = (n_total > 0) and (most_common_count / n_total >= 0.9)

        result = {
            "global_step": global_step,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_windows": n_total,
            "accuracy": accuracy,
            "macro_f1": macro_f1,            # logged only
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
            "invalid_window_details": invalid_window_details,  # raw text for every invalid window
        }
        proxy_eval_history.append(result)

        print_section(f"PROXY EVAL @ step {global_step}")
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
        # A high generation time per window means that the gradient-checkpointing/use_cache switch above does
        # not take effect in this environment (e.g. another library version); reported explicitly here.
        if result["proxy_eval_seconds_per_window"] is not None and result["proxy_eval_seconds_per_window"] > 5.0:
            print(
                f"  *** WARNING: proxy eval took {result['proxy_eval_seconds_per_window']:.2f}s/window "
                f"for only {args.proxy_eval_max_new_tokens} max_new_tokens -- this is slower than "
                f"expected for cached generation. This may indicate the gradient-checkpointing/"
                f"use_cache interaction (see the comment in run_proxy_eval) isn't behaving as "
                f"expected in this environment. Consider reducing --proxy-eval-n-windows or "
                f"--proxy-eval-every-n-evals if this is meaningfully slowing down the overall run. ***"
            )
        if collapse_suspected:
            print(
                f"  *** COLLAPSE SUSPECTED: {most_common_count}/{n_total} predictions are all "
                f"'{most_common_pred}' (>= 90%%). This may be a "
                f"majority-class collapse -- inspect closely, consider stopping this "
                f"run early if this persists across multiple proxy evals in a row. ***"
            )

        with open(proxy_eval_log_path, "w", encoding="utf-8") as f:
            json.dump(proxy_eval_history, f, indent=2)

        run_diagnostics["latest_proxy_eval"] = result
        run_diagnostics["n_proxy_evals_run"] = len(proxy_eval_history)
        dump_run_diagnostics()

        return result

    class ProxyEvalAndStatsCallback(TrainerCallback):
        """Hooks into the Trainer's evaluation schedule (on_evaluate fires when TrainingArguments.eval_steps triggers an
        eval pass): runs the generation-based proxy every --proxy-eval-every-n-evals evals, and writes the collator
        counters and the loss components at every logging step."""
        def __init__(self, trainer_ref_holder):
            self.eval_count = 0
            self.trainer_ref_holder = trainer_ref_holder

        def on_evaluate(self, args_, state, control, **kwargs):
            self.eval_count += 1
            if self.eval_count % max(1, args.proxy_eval_every_n_evals) == 0:
                trainer_instance = self.trainer_ref_holder["trainer"]
                if trainer_instance is not None:
                    run_proxy_eval(trainer_instance, state.global_step)

            # Write a snapshot of the collator counters at every eval as well.
            with open(collator_stats_path, "w", encoding="utf-8") as f:
                json.dump(collator_stats, f, indent=2, default=str)
            if collator_stats.get("label_weight_fallback_count", 0) > 0:
                print(
                    f"\n*** WARNING: collator_stats shows "
                    f"{collator_stats['label_weight_fallback_count']} example(s) hit a label-"
                    f"weight fallback (weight defaulted to 1.0 instead of the intended class "
                    f"weight) -- see {collator_stats_path} for examples. This should be rare/"
                    f"zero; investigate if this count is growing. ***\n"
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
            # Log the two loss COMPONENTS, not just the combined loss, at every logging_steps interval, so that a
            # stuck term is visible while the combined loss still looks fine. The value is the MEAN over all
            # micro-batches since the last on_log call (grad_accumulation_steps x logging_steps of them).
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

                # Also track an exponential moving average (EMA, alpha=0.1) of each component. The raw label_loss is
                # volatile by design: it is a weighted mean over 1-2 tokens per example, and the class weights
                # amplify rare classes, so a single rare-class error can dominate an interval. The EMA makes the
                # trend readable; it is used for logging only and does NOT enter the loss or the gradients.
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

                # Also append to a JSON history on disk (raw and EMA values), so that the loss components can be
                # plotted afterwards.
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
    est_seconds_per_step = 4.45  # measured on the RTX A4500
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
        warmup_ratio=args.warmup_ratio,  # see --warmup-ratio
        lr_scheduler_type=args.lr_scheduler_type,  # cosine decay to ~0 in the reported run
        max_grad_norm=args.max_grad_norm,  # see --max-grad-norm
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
        remove_unused_columns=False,  # needed so our extra batch keys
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
    print(f"Label-loss alpha: {args.label_loss_alpha}")
    print(f"Proxy eval: every {args.proxy_eval_every_n_evals} eval checkpoint(s), "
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

    # Catch torch.cuda.OutOfMemoryError (and a RuntimeError with "CUDA out of memory", depending on the torch/CUDA
    # version) around trainer.train(): print diagnostics, try to save the in-memory adapter, print recovery
    # instructions and exit. Training must not continue in the same process, since the CUDA context may be
    # degraded; restart with --resume-from-checkpoint auto, which continues from the last complete checkpoint.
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

    # The FINAL evaluation uses the FULL validation set (val_dataset_full), not the stratified subset used during
    # training (see --eval-subset-size), so that the reported final eval_loss covers all validation windows.
    print(f"\nRunning FINAL evaluation on the FULL val set ({len(val_windows)} windows, "
          f"not the {len(val_windows_for_training_eval)}-window during-training subset) -- "
          f"this may take a while (a real run measured ~61 minutes for a full-val-set pass).")

    # Training has finished at this point, but the adapter is saved to its final directory only in Step 9. If this
    # full validation pass runs out of memory, save the adapter immediately and report a missing eval_loss
    # instead of losing the run.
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

        # Save the adapter first; Step 9 below saves it again (harmless overwrite).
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

    # One final proxy eval on the best checkpoint (reloaded by load_best_model_at_end=True), so that the LAST entry of
    # proxy_eval_log.json corresponds to the adapter being saved, not to the last training step.
    print_section("STEP 8b: final proxy eval on the saved (best) checkpoint")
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