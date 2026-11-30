"""calibrate.py -- measure fast-path vs reference logit drift on CALIBRATION windows (never the demo/test windows).
usage: calibrate.py <recording> <n_windows> <out.json>
Reference = model.generate exactly as classify_tool (greedy, rep 1.0, label-stop), with output_scores."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, sys, time, re, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_live as RL
from model_verdict import real_verdict_fn
import prompt_parity, rpc_sim

rng, n, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
outp = str((Path(RL.ORIG_CWD) / outp).resolve())
rec = RL.SIM / "recordings"
store = rpc_sim.load_store(rec / f"{rng}.rpc.jsonl.gz")
for k, v in store.items():
    if k.startswith("eth_getBlockByNumber|"):
        res = (json.loads(v["r"]) if isinstance(v["r"], str) else v["r"]).get("result") or {}
        prompt_parity._BLOCK_TS_CACHE[int(res["number"], 16)] = int(res["timestamp"], 16)
wins = [json.loads(l)["window"] for l in open(rec / f"{rng}.windows.jsonl", encoding="utf-8")][:n]

real_verdict_fn(RL.ADAPTER, 2, 512, lora_merge=True, lessons_placement="before_response", lessons_style="worked_example")
import classify_tool as ct, torch
from transformers import StoppingCriteria, StoppingCriteriaList
from fastpath import FastVerdict, LABEL_DONE
model, tok = ct._MODEL_CACHE["model"], ct._MODEL_CACHE["tokenizer"]
INT8 = "--int8" in sys.argv
if INT8:
    import int8_fast
    print("[calib] INT8 linears installed:", int8_fast.install(model), flush=True)
fv = FastVerdict(ct, model, tok, RL.REF_KW, delta=0.0, int8=INT8, compile="--compile" in sys.argv)


class Stop(StoppingCriteria):
    def __init__(self, plen): self.plen = plen
    def __call__(self, input_ids, scores, **k):
        g = input_ids[0, self.plen:]
        return torch.tensor([g.shape[0] >= 3 and bool(LABEL_DONE.search(tok.decode(g[-32:], skip_special_tokens=True)))],
                            device=input_ids.device)


rows = []
for i, w in enumerate(wins):
    t = fv.templated(w)
    # sanity: same prompt text as the reference classify path
    ref_res = ct.classify_windows_batch([w], **RL.REF_KW, stop_after_label=True)[0]
    enc = tok([t], return_tensors="pt", padding=True, truncation=True, max_length=17920).to(model.device)
    plen = enc["input_ids"].shape[1]
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=512, do_sample=False, repetition_penalty=ct.REPETITION_PENALTY,
                           no_repeat_ngram_size=ct.NO_REPEAT_NGRAM_SIZE, pad_token_id=tok.pad_token_id,
                           stopping_criteria=StoppingCriteriaList([Stop(plen)]), output_scores=True,
                           return_dict_in_generate=True)
    ref_tokens = g.sequences[0, plen:].tolist()
    ref_scores = [s[0].float().cpu() for s in g.scores]
    same_as_classify = tok.decode(ref_tokens, skip_special_tokens=True).strip() == (ref_res.get("raw_text") or "")
    torch.cuda.synchronize(); tf = time.perf_counter()
    f = fv.verdict(w, return_logits=True)
    torch.cuda.synchronize(); fast_s = time.perf_counter() - tf
    row = {"i": i, "same_as_classify": same_as_classify, "ref_tokens": len(ref_tokens), "fast_s": round(fast_s, 4)}
    if f is None:
        row["fast"] = "fallback:" + ",".join(fv.stats["fallback"]);
    else:
        k = min(len(f["tokens"]), len(ref_tokens))
        row["tokens_equal"] = f["tokens"] == ref_tokens
        drift = [float((f["logit_rows"][j] - ref_scores[j]).abs().max()) for j in range(k)]
        # pair drift: change of (top1 - v) between paths, over every competitor v within 10 logits of the ref top1
        pd = []
        for j in range(k):
            r, fr = ref_scores[j], f["logit_rows"][j]
            a = int(r.argmax()); near = (r[a] - r) < 10.0
            pd.append(float((((fr[a] - fr) - (r[a] - r))[near]).abs().max()))
        row["pair_drift"] = max(pd)
        top = [torch.topk(ref_scores[j], 2).values for j in range(len(ref_scores))]
        row.update(max_drift=max(drift), ref_min_margin=float(min(v[0] - v[1] for v in top)),
                   fast_min_margin=f["min_margin"], label=f["label"])
    rows.append(row)
    if i % 25 == 0:
        print(f"[calib] {i}/{len(wins)} {row}", flush=True)

ok = [r for r in rows if "max_drift" in r]
dr = sorted(r["max_drift"] for r in ok)
mm = sorted(r["ref_min_margin"] for r in ok)
summary = {"n": len(rows), "fast_ok": len(ok), "same_as_classify": sum(r["same_as_classify"] for r in rows),
           "tokens_equal": sum(r.get("tokens_equal", False) for r in ok),
           "drift_max": dr[-1], "drift_p99": dr[int(0.99 * (len(dr) - 1))], "drift_median": st.median(dr),
           "pair_drift_max": max(r["pair_drift"] for r in ok),
           "pair_drift_p999": sorted(r["pair_drift"] for r in ok)[int(0.999 * (len(ok) - 1))],
           "fallback_rate_if_delta": {d: round(sum(m < d for m in mm) / len(mm), 4) for d in (0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0)},
           "fast_s_mean": round(st.mean(r["fast_s"] for r in rows), 4)}
json.dump({"summary": summary, "rows": rows}, open(outp, "w"), indent=1)
print(json.dumps(summary, indent=1))
