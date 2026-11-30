"""Continue the v23 bare/tier1-3 test outputs that were cut off at the
200-token generation limit, so the hallucination / evidence-quality metrics
(trust_metrics.py) can be computed on full-length answers.

Accuracy is NOT touched: for every window the saved 200-token text is kept
verbatim and the model only continues it (greedy, same model / prompt /
templating as eval_routed_tiers.py) up to 1024 new tokens in total. The label
field is emitted in the first tokens, so `true`/`pred` are copied unchanged
from the original raw files. Originals in results/ are only read.

Output: results/full_length_trust_v23/
  v23_<cond>_cont.jsonl     continued windows (resumable)
  v23_<cond>_full_raw.jsonl original complete + continued, one row per window
  v23_<cond>_full_trust.json trust_metrics.compute() result
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import argparse, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = _paths.MODEL_OUTPUTS
OUT = RES / "full_length_trust_v23"
SRC = {"tier0": "v23_bare_tier0_tier0_raw.jsonl", "tier1": "v23_tier1_tier1_raw.jsonl",
       "tier2": "v23_tier2_tier2_raw.jsonl", "tier3": "v23_tier3_tier3_raw.jsonl"}
NAME = {"tier0": "bare_tier0", "tier1": "tier1", "tier2": "tier2", "tier3": "tier3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=str(_paths.ADAPTER))
    ap.add_argument("--test-file", default=str(_paths.TEST_FILE))
    ap.add_argument("--example-store", default=str(_paths.EXAMPLE_STORE))
    ap.add_argument("--base-model", default=_paths.BASE_MODEL_ID)
    ap.add_argument("--total-new-tokens", type=int, default=1024)
    ap.add_argument("--orig-new-tokens", type=int, default=200)
    ap.add_argument("--conditions", default="tier0,tier1,tier2,tier3")
    ap.add_argument("--token-budget", type=int, default=16000)
    ap.add_argument("--max-batch", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    from prompt_format import format_prompt as bare_fp
    from raft_format_prompt_routed import make_raft_format_prompt_routed
    from target_format import extract_first_json_object
    import trust_metrics

    rows = json.load(open(a.test_file, encoding="utf-8"))
    windows = {w["window_id"]: w for w in rows}
    tok = AutoTokenizer.from_pretrained(a.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb,
                                                 device_map="auto", attn_implementation="flash_attention_2")
    model = PeftModel.from_pretrained(model, a.adapter_dir)
    model.eval()

    def _bare(window, **kw):
        return bare_fp(window, **{k: v for k, v in kw.items() if k.startswith("max_normal")})
    fps = {"tier0": _bare,
           "tier1": make_raft_format_prompt_routed(tier_override=1),
           "tier2": make_raft_format_prompt_routed(tier_override=2),
           "tier3": make_raft_format_prompt_routed(tier_override=3, store_path=a.example_store or None)}
    extra = a.total_new_tokens - a.orig_new_tokens

    for cond in [c.strip() for c in a.conditions.split(",") if c.strip()]:
        orig = [json.loads(l) for l in open(RES / SRC[cond], encoding="utf-8")]
        todo = [r for r in orig if not isinstance(extract_first_json_object(r["generated"])[0], dict)]
        cont_path = OUT / f"v23_{NAME[cond]}_cont.jsonl"
        done = {}
        if cont_path.exists():
            for l in open(cont_path, encoding="utf-8"):
                try:
                    r = json.loads(l); done[r["window_id"]] = r
                except Exception:
                    pass
        todo = [r for r in todo if r["window_id"] not in done]
        print(f"[{cond}] {len(orig)} windows, {len(todo)} to continue ({len(done)} already done)", flush=True)

        items = []
        for r in todo:
            prompt = fps[cond](windows[r["window_id"]], max_normal_transactions=None)
            t = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True)
            items.append((r, t + r["generated"]))
        lens = [len(t) // 3 for _, t in items]
        order = sorted(range(len(items)), key=lambda i: lens[i])
        batches, cur, cur_max = [], [], 0
        for i in order:
            nm = max(cur_max, lens[i])
            if cur and ((len(cur) + 1) * nm > a.token_budget or len(cur) >= a.max_batch):
                batches.append(cur); cur, cur_max = [i], lens[i]
            else:
                cur.append(i); cur_max = nm
        if cur:
            batches.append(cur)

        t0, n = time.time(), 0
        with open(cont_path, "a", encoding="utf-8") as fo:
            for b in batches:
                enc = tok([items[i][1] for i in b], return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=extra, do_sample=False,
                                         pad_token_id=tok.pad_token_id, use_cache=True)
                for j, i in enumerate(b):
                    r = items[i][0]
                    more = tok.decode(out[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    fo.write(json.dumps({"window_id": r["window_id"], "true": r["true"], "pred": r["pred"],
                                         "generated": r["generated"] + more,
                                         "continued_tokens": int((out[j][enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())}) + "\n")
                fo.flush()
                n += len(b)
                el = time.time() - t0
                print(f"  [{cond}] {n}/{len(items)}  {el/60:.1f} min  eta {el/n*(len(items)-n)/60:.0f} min", flush=True)
                del enc, out
                torch.cuda.empty_cache()

        done = {json.loads(l)["window_id"]: json.loads(l) for l in open(cont_path, encoding="utf-8")}
        full_path = OUT / f"v23_{NAME[cond]}_full_raw.jsonl"
        with open(full_path, "w", encoding="utf-8") as f:
            for r in orig:
                f.write(json.dumps(done.get(r["window_id"], r)) + "\n")
        res, nrows = trust_metrics.compute(cond, str(full_path), windows, {})
        json.dump(res, open(OUT / f"v23_{NAME[cond]}_full_trust.json", "w"), indent=1)
        c = res["all"]["ALL"]["complete_json"]
        print(f"[{cond}] DONE rows={nrows} complete_json={c}", flush=True)


if __name__ == "__main__":
    main()
