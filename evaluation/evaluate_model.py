"""Routed-RAG tier ablation eval: run the same greedy classifier over a test
set at each content_router tier + the corrupted-context causal-dependency
check, and report classification metrics (accuracy, per-label P/R/F1,
confusion matrix, TP/FP/FN/TN) plus benign->attack false-positive rate.

  tier0    bare (no retrieved context)
  tier1    + heuristic checklist(s) + disambiguation rule(s) for the routed
           candidate label(s)                                <- always-on floor
  tier2    + Monte-Carlo heuristic weights for the same candidates
  tier3    + MI/co-occurrence findings + worked examples for the same
           candidates (examples picked by ROUTING, not embedding search --
           see raft_prompt.pick_worked_examples; reinstated 2026-09-22)
           <- training default
  corrupt  tier3 depth, but for the true label's CONFUSABLE label instead of
           route()'s actual output (plausible, not random) -- including a
           plausible-but-wrong worked example
           -> if accuracy stays ~tier3, the model isn't really using the
              retrieved content

This is the routed-system replacement for eval_v17_tiers_v2.py (which still
renders the old neighbour-search context via raft_format_prompt.py). No
precomputed neighbours needed here -- content_router.route() derives
candidates straight from each window's own transactions, so any test split
with `transactions` + `label` + `window_id` works directly. --example-store
supplies the tier3/corrupt worked-example pool (a TRAIN windows file); pass
--example-store '' to render tier3 without examples.

Usage:
  python eval_routed_tiers.py --adapter-dir full_scale_output_v22/<BEST> \
      --test-file raft_splits_v16/test_raft.json
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, time, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _classification_metrics(y_true, y_pred, labels):
    """Full multiclass report for one tier condition.

    Per label (one-vs-rest): precision, recall, f1, support, tp, fp, fn, tn,
    and one-vs-rest accuracy = (tp+tn)/n.
    Also: confusion matrix, macro/weighted averages of P/R/F1, overall accuracy.
    Predictions not in `labels` (e.g. '<INVALID>') get an extra confusion
    column; they contribute FN for the true label and do not inflate a label FP.
    """
    n = len(y_true)
    label_set = set(labels)
    # Confusion: rows = true (labels only), cols = pred (labels + optional <INVALID>)
    has_other = any(p not in label_set for p in y_pred)
    col_labels = list(labels) + (["<INVALID>"] if has_other else [])
    idx = {l: i for i, l in enumerate(col_labels)}
    matrix = [[0 for _ in col_labels] for _ in labels]
    tp = collections.Counter()
    fp = collections.Counter()
    fn = collections.Counter()
    for t, p in zip(y_true, y_pred):
        p_col = p if p in idx else "<INVALID>"
        if t in label_set and p_col in idx:
            matrix[labels.index(t)][idx[p_col]] += 1
        if t == p and t in label_set:
            tp[t] += 1
        else:
            if p in label_set:
                fp[p] += 1
            if t in label_set:
                fn[t] += 1

    per_label = {}
    for l in labels:
        tpi, fpi, fni = tp[l], fp[l], fn[l]
        tni = n - tpi - fpi - fni  # one-vs-rest TN
        prec = tpi / (tpi + fpi) if (tpi + fpi) else 0.0
        rec = tpi / (tpi + fni) if (tpi + fni) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        support = tpi + fni  # true count for this label
        ovr_acc = (tpi + tni) / n if n else 0.0
        per_label[l] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
            "tp": tpi,
            "fp": fpi,
            "fn": fni,
            "tn": tni,
            "accuracy_ovr": ovr_acc,
        }

    supports = [per_label[l]["support"] for l in labels]
    sum_sup = sum(supports) or 1
    macro = {
        "precision": sum(per_label[l]["precision"] for l in labels) / len(labels),
        "recall": sum(per_label[l]["recall"] for l in labels) / len(labels),
        "f1": sum(per_label[l]["f1"] for l in labels) / len(labels),
    }
    weighted = {
        "precision": sum(per_label[l]["precision"] * per_label[l]["support"] for l in labels) / sum_sup,
        "recall": sum(per_label[l]["recall"] * per_label[l]["support"] for l in labels) / sum_sup,
        "f1": sum(per_label[l]["f1"] * per_label[l]["support"] for l in labels) / sum_sup,
    }
    overall_acc = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0

    return {
        "accuracy": overall_acc,
        "macro_avg": macro,
        "weighted_avg": weighted,
        "per_label": per_label,
        # backward-compatible aliases used by older report readers
        "macro_f1": macro["f1"],
        "per_label_f1": {l: per_label[l]["f1"] for l in labels},
        "confusion_matrix": {
            "true_labels": list(labels),
            "pred_labels": col_labels,
            "matrix": matrix,  # matrix[i][j] = count true=true_labels[i], pred=pred_labels[j]
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True,
                    help="LoRA adapter folder; 'none' = untuned base model (component ablation, row A0)")
    ap.add_argument("--test-file", default=str(_paths.TEST_FILE))
    ap.add_argument("--example-store", default=str(_paths.EXAMPLE_STORE),
                    help="TRAIN windows JSON used as the tier3 worked-example pool "
                         "(routed retrieval -- see raft_prompt.pick_worked_examples). "
                         "Pass '' to disable examples (tier3 = heuristics+weights+MI only).")
    ap.add_argument("--base-model", default=_paths.BASE_MODEL_ID)
    ap.add_argument("--max-seq-length", type=int, default=17920)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conditions", default="tier0,tier1,tier2,tier3,corrupt",
                    help="comma list from tier0,tier1,tier2,tier3,corrupt")
    ap.add_argument("--token-budget", type=int, default=16000,
                    help="cap on batch_size * max_len_in_batch tokens -- adaptive "
                         "batching: many short windows batch together, the longest "
                         "windows run alone.")
    ap.add_argument("--max-batch", type=int, default=12,
                    help="hard cap on windows per batch regardless of token budget")
    ap.add_argument("--out", default=str(_paths.MODEL_OUTPUTS / "routed_tier_ablation.json"))
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from prompt_format import format_prompt as bare_fp
    from target_format import normalize_label
    from raft_format_prompt_routed import (
        make_raft_format_prompt_routed, make_corrupted_format_prompt_routed,
    )

    def extract_label_from_partial_json(gen):
        try:
            return json.loads(gen).get("label")
        except Exception:
            pass
        i = gen.find('"label":')
        if i == -1:
            return None
        rem = gen[i + 8:].strip()
        if rem.startswith('"'):
            e = rem.find('"', 1)
            return (rem[1:e] if e != -1 else None)
        m = "".join(c for c in rem[:4] if c.isdigit())
        return m or None

    rows = json.load(open(a.test_file, encoding="utf-8"))
    if a.limit:
        rows = rows[:a.limit]
    labels = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]

    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # required for batched decoder-only generation
    # Match training/deployment exactly (4-bit nf4).
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        a.base_model, quantization_config=bnb_config, device_map="auto",
        attn_implementation="flash_attention_2")
    if a.adapter_dir.lower() != "none":
        model = PeftModel.from_pretrained(model, a.adapter_dir)
    model.eval()

    def _bare(window, **kw):  # tier 0
        return bare_fp(window, **{k: v for k, v in kw.items() if k.startswith("max_normal")})

    store_path = a.example_store or None
    all_conds = {
        "tier0": _bare,
        "tier1": make_raft_format_prompt_routed(tier_override=1),
        "tier2": make_raft_format_prompt_routed(tier_override=2),
        "tier3": make_raft_format_prompt_routed(tier_override=3, store_path=store_path),
        "corrupt": make_corrupted_format_prompt_routed(tier=3, store_path=store_path),
        # tier-2 context of the true label's confusable label (same tier as deployed; component ablation)
        "corrupt2": make_corrupted_format_prompt_routed(tier=2),
    }
    want = [c.strip() for c in a.conditions.split(",") if c.strip()]
    conds = {k: all_conds[k] for k in want}

    # Resume support: an already-finished condition's result survives a kill
    # and is skipped on a re-run with the same --out.
    out_path = Path(a.out)
    report = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}
    if report:
        print(f"[resume] {sorted(report)} already done, skipping those", flush=True)

    def make_batches(order, lens, token_budget, max_batch):
        """Greedy token-budget batching, same as eval_v17_tiers_v2.py: keep
        adding to the current batch while (count+1) * max(len_in_batch) stays
        under budget. Short windows pack densely; long windows fall out to
        batch=1 on their own."""
        batches, cur, cur_max = [], [], 0
        for i in order:
            L = lens[i]
            new_max = max(cur_max, L)
            if cur and ((len(cur) + 1) * new_max > token_budget or len(cur) >= max_batch):
                batches.append(cur)
                cur, cur_max = [i], L
            else:
                cur.append(i); cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    for name, fp in conds.items():
        if name in report:
            continue
        # Pre-render every prompt + its templated text once, then sort by
        # length so each batch groups similar-length windows.
        templated = []
        for w in rows:
            prompt = fp(w, max_normal_transactions=None)
            msgs = [{"role": "user", "content": prompt}]
            t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            templated.append((w, t))
        lens = [len(t) // 3 for _, t in templated]  # rough char->token proxy for bucketing only
        order = sorted(range(len(templated)), key=lambda i: lens[i])
        batches = make_batches(order, lens, a.token_budget, a.max_batch)

        y_true = [None] * len(rows)
        y_pred = [None] * len(rows)
        t0 = time.time()
        done = 0
        raw_path = out_path.with_name(f"{out_path.stem}_{name}_raw.jsonl")
        # Within-condition resume: reuse rows already in the raw jsonl (greedy
        # decoding is deterministic, so they are identical to a fresh run).
        wid2idx = {w.get("window_id"): i for i, (w, _) in enumerate(templated)}
        if raw_path.exists():
            for line in raw_path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                i = wid2idx.get(r.get("window_id"))
                if i is not None and y_pred[i] is None:
                    y_true[i], y_pred[i] = r["true"], r["pred"]
                    done += 1
            print(f"  [resume-in-condition] {name}: {done} windows reused from {raw_path.name}", flush=True)
        raw_f = raw_path.open("a", encoding="utf-8")
        batches = [[i for i in b if y_pred[i] is None] for b in batches]
        batches = [b for b in batches if b]
        for idxs in batches:
            batch_texts = [templated[i][1] for i in idxs]
            enc = tok(batch_texts, return_tensors="pt", truncation=True, padding=True,
                      max_length=a.max_seq_length).to(model.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                   pad_token_id=tok.pad_token_id, use_cache=True)
            gen_only = g[:, enc["input_ids"].shape[1]:]
            for row_i, idx in enumerate(idxs):
                w = templated[idx][0]
                txt = tok.decode(gen_only[row_i], skip_special_tokens=True).strip()
                pr = extract_label_from_partial_json(txt)
                try:
                    pr = str(normalize_label(pr)) if pr is not None else "<INVALID>"
                except Exception:
                    pr = "<INVALID>"
                true_lab = str(normalize_label(w.get("label")))
                y_true[idx] = true_lab
                y_pred[idx] = pr
                raw_f.write(json.dumps({"window_id": w.get("window_id"), "true": true_lab,
                                        "pred": pr, "generated": txt}) + "\n")
            raw_f.flush()
            done += len(idxs)
            print(f"  {name} {done}/{len(rows)} batch={len(idxs)} {time.time()-t0:.0f}s", flush=True)
        raw_f.close()

        # Hallucination / evidence / explanation metrics, same as
        # eval_v17_tiers_v2.py -- guarded so a metrics problem never breaks
        # the eval itself.
        try:
            import trust_metrics
            _res, _ = trust_metrics.compute(name, str(raw_path), {w.get("window_id"): w for w in rows}, {})
            _tot = _res["all"].get("ALL") or {}
            json.dump(_res, open(out_path.with_name(f"{out_path.stem}_{name}_trust.json"), "w"), indent=1)
            print("  [trust] " + "  ".join(f"{k}={_tot[k]['rate']:.3f}" for k in
                  ("complete_json", "fabricated_hash", "invented_role", "txroles_agreement", "expl_contradiction") if _tot.get(k)), flush=True)
        except Exception as _e:
            print(f"  [trust] metrics skipped: {_e}", flush=True)

        metrics = _classification_metrics(y_true, y_pred, labels)
        bn = [(t, p) for t, p in zip(y_true, y_pred) if t == "benign"]
        fp_rate = sum(1 for t, p in bn if p not in ("benign", "<INVALID>")) / max(len(bn), 1)
        invalid = sum(1 for p in y_pred if p == "<INVALID>") / len(y_pred)
        report[name] = {
            **metrics,
            "benign_fp_rate": fp_rate,
            "invalid_json": invalid,
            "wall_seconds": time.time() - t0,
        }
        out_path.parent.mkdir(exist_ok=True)
        json.dump(report, open(out_path, "w", encoding="utf-8"), indent=2)
        print(f"\n[{name}] acc={metrics['accuracy']:.3f}  "
              f"macroP/R/F1={metrics['macro_avg']['precision']:.3f}/"
              f"{metrics['macro_avg']['recall']:.3f}/{metrics['macro_avg']['f1']:.3f}  "
              f"weightedF1={metrics['weighted_avg']['f1']:.3f}  "
              f"benign_FP={fp_rate:.3f}  invalid={invalid:.3f}  "
              f"({time.time()-t0:.0f}s)  [saved]")
        print(f"  {'label':>8} {'P':>6} {'R':>6} {'F1':>6} {'sup':>5} "
              f"{'TP':>4} {'FP':>4} {'FN':>4} {'TN':>5}")
        for l in labels:
            pl = metrics["per_label"][l]
            print(f"  {l:>8} {pl['precision']:6.3f} {pl['recall']:6.3f} {pl['f1']:6.3f} "
                  f"{pl['support']:5d} {pl['tp']:4d} {pl['fp']:4d} {pl['fn']:4d} {pl['tn']:5d}")

    print(f"\nall requested conditions done -> {a.out}")
    print("\nREAD: tier3 > tier2 > tier1 > tier0 => retrieval helps (more=better).")
    print("      tier1 already includes disambiguation rules (always-on since the")
    print("      router-based rebuild), so most of the gain over tier0 is expected")
    print("      at tier1, not tier3 -- unlike the old neighbour-based ablation.")
    print("      tier3 ~= corrupt => model is NOT depending on retrieved content.")


if __name__ == "__main__":
    main()
