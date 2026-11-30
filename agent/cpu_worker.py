"""cpu_worker.py (2026-10-06) -- OPTION 2 lever 10 (opt-in): a CPU side-worker that runs the SAME fast path on the
Xeon's AMX units for a share of the smallest windows, in parallel with the GPU.

Same model bit-for-bit: the GPU process exports its in-memory weights (NF4-dequantised base + merged LoRA, bf16) with
export_weights(); the worker builds a plain Llama skeleton from the same config and loads exactly those tensors.
Arithmetic differs from the GPU (CPU bf16 kernels, SDPA attention), so -- like every option-2 lever -- the CPU path
is validated on the full-test windows it would receive and on the live decisions before use.

API (used by fastpipe2.py --cpu-worker):
  export_weights(model, path)               GPU process, start-up only
  cpu_worker_main(path, cfg_dir, q_in, q_out, ready, nthreads)   separate process"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _plain_key(k):
    for pre in ("base_model.model.", "base_model."):
        if k.startswith(pre):
            k = k[len(pre):]
    return k


def export_weights(model, path):
    import torch
    from safetensors.torch import save_file
    sd = {}
    for k, v in model.state_dict().items():
        if "lora_" in k:
            continue
        sd[_plain_key(k)] = v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    if "lm_head.weight" in sd and "model.embed_tokens.weight" in sd and sd["lm_head.weight"].data_ptr() == sd["model.embed_tokens.weight"].data_ptr():
        del sd["lm_head.weight"]                                     # tied
    save_file(sd, str(path))
    return len(sd)


def load_cpu_model(path, cfg_dir, nthreads):
    import torch
    torch.set_num_threads(nthreads)
    from transformers import AutoConfig, AutoModelForCausalLM
    from safetensors.torch import load_file
    cfg = AutoConfig.from_pretrained(cfg_dir)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    sd = load_file(str(path))
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    if "lm_head.weight" in missing and getattr(cfg, "tie_word_embeddings", False):
        m.tie_weights(); missing = [k for k in missing if k != "lm_head.weight"]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    # non-persistent buffers (rotary inv_freq) are not in the state dict -> rebuild those modules on the CPU
    for name, mod in list(m.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)):
            parent, child = (name.rsplit(".", 1) if "." in name else ("", name))
            new = type(mod)(config=cfg)
            setattr(m.get_submodule(parent) if parent else m, child, new)
    left = [n for n, b in m.named_buffers() if b.is_meta] + [n for n, p in m.named_parameters() if p.is_meta]
    assert not left, left[:5]
    m.eval()
    return m


def cpu_worker_main(path, cfg_dir, q_in, q_out, ready, nthreads, levers):
    sys.path.insert(0, str(HERE))
    import ref_live as RL
    import lesson_store as ls
    import torch
    m = load_cpu_model(path, cfg_dir, nthreads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RL.ADAPTER)
    import classify_tool as ct
    from fastpath import FastVerdict, MARKER
    fv = FastVerdict(ct, m, tok, RL.REF_KW, delta=0.0, max_steps=150, **levers)
    for ptext in json.load(open(HERE / "realtime_prefix_texts.json", encoding="utf-8")):
        fv._prefix(ptext)                                         # start-up pre-warm on CPU
    ready.set()
    print(f"[cpu] ready ({nthreads} threads, {len(fv.prefix)} prefixes)", flush=True)
    while True:
        msg = q_in.get()
        if msg[0] == "done":
            break
        _, t, d, ptext, ids = msg
        tv = time.time()
        r = fv.verdict(None, prepared=(ptext + MARKER, ids.tolist()))
        if r is not None:
            lab, path_, raw = str(ls._normalize_label(r["label"])), "cpu", r["text"]
        else:
            lab, path_, raw = "None", "cpu_fail", None              # caller re-runs these on the GPU
        q_out.put(("cpuwin", t, d, lab, path_, time.time() - tv, raw))
