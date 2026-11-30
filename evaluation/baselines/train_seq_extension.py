"""Sequence extension (NOT Varun's model): a 9-class LSTM over the window, one step per transaction.
Each step = the same 7 Varun features (standardised per feature on train txs), in stored window order (the order v23
sees), padded to the 20-tx cap and packed so padding is ignored. Last hidden state -> linear -> 9 classes.
Grid (validation macro-F1, seed 0): hidden {64, 128} x lr {1e-3, 3e-3} x class balancing {none, balanced-CE};
1 layer, batch 128, Adam, up to 60 epochs, epoch chosen by validation macro-F1 (validation only; test never used).
usage: train_seq_extension.py -> ../outputs/seq_ext_runs.json, ../outputs/seq_ext_models.pt
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, itertools, time
import numpy as np, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from baselines_common import load_features, metrics, mcnemar, basis, OUT, LABELS

GRID = [dict(hidden=h, lr=l, balance=b) for h, l, b in itertools.product([64, 128], [1e-3, 3e-3], ["none", "balanced"])]
SEEDS = [0, 1, 2, 3, 4]; EPOCHS = 60; CAP = 20; DEV = "cuda" if torch.cuda.is_available() else "cpu"


class SeqLSTM(nn.Module):
    def __init__(s, h):
        super().__init__(); s.l = nn.LSTM(7, h, batch_first=True); s.o = nn.Linear(h, len(LABELS))

    def forward(s, x, lens):
        _, (h, _) = s.l(pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        return s.o(h[-1])


def tensors(Fs, mu, sd):
    X = np.zeros((len(Fs), CAP, 7), dtype=np.float32); L = np.zeros(len(Fs), dtype=np.int64)
    for i, F in enumerate(Fs):
        F = (np.asarray(F, dtype=np.float32)[:CAP] - mu) / sd; X[i, :len(F)] = F; L[i] = len(F)
    return torch.tensor(X), torch.tensor(L)


def predict(m, X, L):
    m.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(L), 1024):
            out.append(m(X[b:b + 1024].to(DEV), L[b:b + 1024]).argmax(1).cpu())
    return torch.cat(out).numpy()


def train(cfg, seed, D):
    torch.manual_seed(seed); np.random.seed(seed)
    (Xt, Lt, yt), (Xv, Lv, yv) = D["train"], D["val"]
    cnt = np.bincount(yt, minlength=len(LABELS))
    w = torch.tensor(len(yt) / (len(cnt) * cnt), dtype=torch.float32).to(DEV) if cfg["balance"] == "balanced" else None
    m = SeqLSTM(cfg["hidden"]).to(DEV); opt = torch.optim.Adam(m.parameters(), cfg["lr"]); lossf = nn.CrossEntropyLoss(weight=w)
    Yt = torch.tensor(yt); best = (-1, None, 0)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(Yt))
        for b in range(0, len(perm), 128):
            i = perm[b:b + 128]; loss = lossf(m(Xt[i].to(DEV), Lt[i]), Yt[i].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        f = metrics(yv, predict(m, Xv, Lv))["macro_f1"]
        if f > best[0]:
            best = (f, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep + 1)
    m.load_state_dict(best[1]); return m, best[2], best[0]


def main():
    t0 = time.time(); F = load_features()
    allt = np.concatenate([np.asarray(f, dtype=np.float32) for f in F["train"][0]]); mu, sd = allt.mean(0), allt.std(0) + 1e-6
    D = {s: (*tensors(F[s][0], mu, sd), F[s][1]) for s in ("train", "val", "test")}
    B = basis(); true = B["true"]; ids = F["test"][2]
    grid = []
    for c in GRID:
        _, ep, f = train(c, 0, D); grid.append({**c, "best_epoch": ep, "val_macro_f1": f}); print("grid", grid[-1], flush=True)
    g = max(grid, key=lambda x: x["val_macro_f1"]); cfg = {k: g[k] for k in GRID[0]}
    runs = {}; states = {"mu": mu, "sd": sd, "cfg": cfg}
    for s in SEEDS:
        m, ep, _ = train(cfg, s, D)
        pv = predict(m, D["val"][0], D["val"][1]); pt = predict(m, D["test"][0], D["test"][1])
        ptd = {i: LABELS[k] for i, k in zip(ids, pt)}
        runs[s] = {"best_epoch": ep, "val": metrics(D["val"][2], pv), "test": metrics(D["test"][2], pt),
                   "mcnemar_vs_A_v23_alone": mcnemar(true, B["A_v23_alone"], ptd),
                   "mcnemar_vs_B_22_rules": mcnemar(true, B["B_22_rules"], ptd), "test_pred": ptd}
        states[f"seed{s}"] = {k: v.cpu() for k, v in m.state_dict().items()}
        print("seed", s, "test acc", round(runs[s]["test"]["accuracy"], 4), "mF1", round(runs[s]["test"]["macro_f1"], 4), flush=True)
    json.dump({"grid": grid, "chosen": cfg, "runs": runs, "device": DEV, "epochs_max": EPOCHS},
              open(OUT / "seq_ext_runs.json", "w"), indent=1)
    torch.save(states, OUT / "seq_ext_models.pt"); print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
