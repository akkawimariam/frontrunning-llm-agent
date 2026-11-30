"""Inference time per window of the re-implemented baselines, on the 2,280 test windows, batch size 1
(one window at a time, as in a streaming detector), after 50 warm-up windows.
  feature_s : Varun features f1-f6 + gas-price LSTM (f7) for the window (CPU or GPU for the LSTM step)
  model_s   : classifier forward pass only
  total_s   : both
MLP on CPU = the trained scikit-learn models; MLP on GPU = the same weights copied into torch (sigmoid layers).
Sequence extension = the trained torch LSTM classifier. Seed 0 models; timings do not depend on the seed.
usage: time_inference.py -> ../outputs/varun_timing.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, time, pickle, platform
import numpy as np, torch
from baselines_common import OUT, aggregate
import varun_features as vf
import train_seq_extension as se

WARM = 50


def torch_mlp(m, dev):
    layers = []
    for i, (W, b) in enumerate(zip(m.coefs_, m.intercepts_)):
        layers.append(torch.nn.Linear(W.shape[0], W.shape[1]))
        layers[-1].weight.data = torch.tensor(W.T, dtype=torch.float32); layers[-1].bias.data = torch.tensor(b, dtype=torch.float32)
        if i < len(m.coefs_) - 1:
            layers.append(torch.nn.Sigmoid())
    return torch.nn.Sequential(*layers).to(dev).eval()


def stats(xs):
    xs = np.array(xs[WARM:]); return {"mean_ms": 1e3 * xs.mean(), "median_ms": 1e3 * np.median(xs), "p95_ms": 1e3 * np.percentile(xs, 95), "n": len(xs)}


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def run(dev, ws, lstm, mlp9, ovr, sc, seq, mu, sd):
    out = {k: {"feature_s": [], "model_s": [], "total_s": []} for k in ("mlp_9class", "mlp_ovr", "seq_extension")}
    with torch.no_grad():
        for w in ws:
            t0 = time.perf_counter()
            F, ser, order = vf.base_features(w); F = vf.add_f7(F, ser, order, lstm, dev); sync(dev); t1 = time.perf_counter()
            x = sc.transform(aggregate(F)[None])
            for name, fn in (("mlp_9class", lambda: mlp9(x)), ("mlp_ovr", lambda: ovr(x))):
                t2 = time.perf_counter(); fn(); sync(dev); t3 = time.perf_counter()
                out[name]["feature_s"].append(t1 - t0); out[name]["model_s"].append(t3 - t2); out[name]["total_s"].append(t1 - t0 + t3 - t2)
            X, L = se.tensors([F], mu, sd); t2 = time.perf_counter(); seq(X.to(dev), L).argmax(1).cpu(); sync(dev); t3 = time.perf_counter()
            out["seq_extension"]["feature_s"].append(t1 - t0); out["seq_extension"]["model_s"].append(t3 - t2)
            out["seq_extension"]["total_s"].append(t1 - t0 + t3 - t2)
    return {k: {kk: stats(vv) for kk, vv in v.items()} for k, v in out.items()}


def main():
    ws = vf.load("test"); models = pickle.load(open(OUT / "varun_mlp_models.pkl", "rb")); sc = models["scaler"]
    m9 = models["9class|paper_arch|seed0"]; mo = models["ovr|paper_arch|seed0"]
    st = torch.load(OUT / "seq_ext_models.pt", weights_only=False); res = {}
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        lstm = vf.GasLSTM(); lstm.load_state_dict(torch.load(OUT / "gas_lstm.pt")); lstm.to(dev).eval()
        seq = se.SeqLSTM(st["cfg"]["hidden"]); seq.load_state_dict(st["seed0"]); seq.to(dev).eval()
        if dev == "cpu":
            mlp9 = lambda x: m9.predict_proba(x).argmax(1)
            ovr = lambda x: np.stack([k.predict_proba(x)[:, 1] for k in mo], 1).argmax(1)
        else:
            t9 = torch_mlp(m9, dev); to = [torch_mlp(k, dev) for k in mo]
            mlp9 = lambda x: t9(torch.tensor(x, dtype=torch.float32, device=dev)).argmax(1).cpu()
            ovr = lambda x: torch.cat([torch.sigmoid(k(torch.tensor(x, dtype=torch.float32, device=dev))) for k in to], 1).argmax(1).cpu()
        res[dev] = run(dev, ws, lstm, mlp9, ovr, sc, seq, st["mu"], st["sd"]); print(dev, json.dumps(res[dev], indent=1)[:1500], flush=True)
    res["hardware"] = {"cpu": "Intel Xeon w3-2435 (8C/16T)", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "torch": torch.__version__, "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
                       "protocol": f"batch size 1, {len(ws)} test windows, first {WARM} excluded as warm-up"}
    json.dump(res, open(OUT / "varun_timing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
