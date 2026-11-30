"""Varun et al. (2022) per-transaction features, computed window-only (no node access).

Input: the v23 window files 9- llm model training/raft_splits_v19/{train,val,test}_raft.json (read-only).
The 'role' field is stripped first, exactly as prompt_format.py does; no other field-presence signal is used.

Per transaction t (chain order = blockNumber, transactionIndex):
  f1 gas price of t                                   (log1p of gwei; paper gives no normalisation)
  f2 mean gas price of the window's txs in earlier blocks   (paper: all txs of the last 10 blocks)
  f3 std  of the same set
  f4 mean gas price of the sender's other txs in the window (paper: sender's previous txs on chain)
  f5 std  of the same set
  f6 gas-token usage: GST1 / GST2 / CHI address in `to`, calldata or token transfers
  f7 gas price predicted by an LSTM (1 layer, 100 units) from the previous <=10 txs of the window,
     regardless of role (paper: last 10 non-attack txs; roles are labels, so not usable)
Fallbacks when a set is empty: f2 <- txs earlier in the same block; if still empty f2 = f1, f3 = 0;
f4 = f1, f5 = 0; f7 = f1 for the first tx of a window.

usage: varun_features.py   -> ../outputs/features.npz, ../outputs/gas_lstm.pt, ../outputs/gas_lstm_log.json
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent; OUT = (_paths.RESULTS / "baselines"); OUT.mkdir(exist_ok=True)
SPLITS = _paths.DATA
GAS_TOKENS = ("88d60255f917e3eb94eae199d827dad837fac4cb",   # GST1
              "0000000000b3f879cb30fe243b4dfee438691c04",   # GST2
              "0000000000004946c0e9f43f4dee607b0ef1fa1c")   # CHI
LSTM_LEN = 10                                               # Fig. 4 / "last ten non-attack transactions"
LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "benign"]


def load(split):
    ws = json.load(open(SPLITS / f"{split}_raft.json", encoding="utf-8"))
    for w in ws:
        w["transactions"] = [{k: v for k, v in t.items() if k != "role"} for t in w["transactions"]]
    return ws


def lg(gp):
    return float(np.log1p(int(gp) / 1e9))


def chain_order(w):
    txs = w["transactions"]
    return sorted(range(len(txs)), key=lambda i: (int(txs[i]["blockNumber"]), int(txs[i]["transactionIndex"])))


def gas_token(t):
    s = (str(t.get("to")) + str(t.get("input")) + json.dumps(t.get("token_transfers"), default=str)).lower()
    return float(any(g in s for g in GAS_TOKENS))


def base_features(w):
    """f1-f6 per tx in stored order + the chain-ordered log-gas series used by the LSTM."""
    txs = w["transactions"]; n = len(txs); order = chain_order(w)
    g = [lg(t["gasPrice"]) for t in txs]; blk = [int(t["blockNumber"]) for t in txs]
    snd = [str(t["from"]).lower() for t in txs]; pos = {i: r for r, i in enumerate(order)}
    F = np.zeros((n, 7), dtype=np.float32)
    for i in range(n):
        prev = [g[j] for j in range(n) if blk[j] < blk[i]]
        if not prev:
            prev = [g[j] for j in range(n) if blk[j] == blk[i] and pos[j] < pos[i]]
        own = [g[j] for j in range(n) if j != i and snd[j] == snd[i]]
        F[i, 0] = g[i]
        F[i, 1], F[i, 2] = (np.mean(prev), np.std(prev)) if prev else (g[i], 0.0)
        F[i, 3], F[i, 4] = (np.mean(own), np.std(own)) if own else (g[i], 0.0)
        F[i, 5] = gas_token(txs[i])
    return F, [g[i] for i in order], order


class GasLSTM(nn.Module):
    def __init__(s):
        super().__init__(); s.l = nn.LSTM(1, 100, batch_first=True); s.o = nn.Linear(100, 1)

    def forward(s, x, lens):
        h, _ = s.l(x)
        return s.o(h[torch.arange(len(lens)), lens - 1]).squeeze(-1)


def lstm_samples(series_list):
    X, L, Y = [], [], []
    for s in series_list:
        for i in range(1, len(s)):
            p = s[max(0, i - LSTM_LEN):i]
            X.append(p + [0.0] * (LSTM_LEN - len(p))); L.append(len(p)); Y.append(s[i])
    return torch.tensor(X).unsqueeze(-1), torch.tensor(L), torch.tensor(Y)


def train_gas_lstm(tr_series, va_series, dev, seed=0, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt, Lt, Yt = lstm_samples(tr_series); Xv, Lv, Yv = lstm_samples(va_series)
    m = GasLSTM().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); best = (1e9, None, -1); log = []
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Yt))
        for b in range(0, len(perm), 512):
            idx = perm[b:b + 512]
            loss = ((m(Xt[idx].to(dev), Lt[idx].to(dev)) - Yt[idx].to(dev)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(((m(Xv.to(dev), Lv.to(dev)) - Yv.to(dev)) ** 2).mean())
        log.append({"epoch": ep + 1, "val_mse": v})
        if v < best[0]:
            best = (v, {k: x.detach().clone() for k, x in m.state_dict().items()}, ep + 1)
    m.load_state_dict(best[1])
    return m, {"chosen_epoch_by_val_mse": best[2], "val_mse": best[0], "n_train_samples": len(Yt),
               "n_val_samples": len(Yv), "input_len": LSTM_LEN, "epochs": epochs, "log": log}


def add_f7(F, series, order, m, dev):
    with torch.no_grad():
        n = len(series)
        if n > 1:
            X, L, _ = lstm_samples([series])
            pred = m(X.to(dev), L.to(dev)).cpu().numpy()
        for r, i in enumerate(order):
            F[i, 6] = F[i, 0] if r == 0 else pred[r - 1]
    return F


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"; data = {s: load(s) for s in ("train", "val", "test")}
    base = {s: [base_features(w) for w in ws] for s, ws in data.items()}
    m, log = train_gas_lstm([b[1] for b in base["train"]], [b[1] for b in base["val"]], dev)
    torch.save(m.state_dict(), OUT / "gas_lstm.pt"); json.dump(log, open(OUT / "gas_lstm_log.json", "w"), indent=1)
    m.eval(); arrs = {}
    for s, ws in data.items():
        feats = [add_f7(F, ser, order, m, dev) for (F, ser, order) in base[s]]
        arrs[f"{s}_X"] = np.array(feats, dtype=object)
        arrs[f"{s}_y"] = np.array([LABELS.index(str(w["label"])) for w in ws])
        arrs[f"{s}_ids"] = np.array([w["window_id"] for w in ws])
    np.savez(OUT / "features.npz", **arrs, allow_pickle=True)
    print("gas LSTM:", {k: v for k, v in log.items() if k != "log"})
    for s in data:
        print(s, len(arrs[f"{s}_y"]), "txs:", sum(len(f) for f in arrs[f"{s}_X"]))


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"done in {time.time() - t0:.0f}s")
