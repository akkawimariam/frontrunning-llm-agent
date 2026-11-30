"""int8_fast.py -- OPTIONAL INT8 (W8A8) linear layers for the FAST PATH ONLY.

Each nn.Linear is wrapped; the original bf16 weight stays in place and is used whenever INT8 is switched off
(the exact reference / fallback path) or the row count is too small for the int8 GEMM (decode steps).
When on: weight int8 per output channel (symmetric), activation int8 per token (dynamic, symmetric),
torch._int_mm on the Ampere INT8 tensor cores, int32 -> rescale -> bf16.
Decisions stay exact only through fastpath certification with a delta calibrated FOR THIS MODE."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE = {"on": False}


class Int8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin
        w = lin.weight.data.float()
        s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        self.register_buffer("w_scale", s.squeeze(1).to(torch.float32), persistent=False)
        self.register_buffer("w_q", (w / s).round().clamp(-127, 127).to(torch.int8).contiguous(), persistent=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        rows = x.numel() // self.in_features
        if not STATE["on"] or rows <= 16 or self.in_features % 8 or self.out_features % 8:
            return self.lin(x)
        x2 = x.reshape(rows, self.in_features)
        sa = (x2.abs().amax(dim=1, keepdim=True).float() / 127.0).clamp(min=1e-8)
        xq = (x2.float() / sa).round().clamp(-127, 127).to(torch.int8)
        y = torch._int_mm(xq, self.w_q.t())
        y = (y.float() * sa * self.w_scale).to(x.dtype)
        if self.lin.bias is not None:
            y = y + self.lin.bias
        return y.reshape(*x.shape[:-1], self.out_features)


def install(model, skip=("lm_head",), only=None):
    """wrap Linear layers (default: all decoder linears; `only` = name substrings to include)."""
    n = 0
    for name, m in list(model.named_modules()):
        for cname, child in list(m.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not isinstance(child, nn.Linear) or any(s in full for s in skip):
                continue
            if only and not any(o in full for o in only):
                continue
            setattr(m, cname, Int8Linear(child)); n += 1
    torch.cuda.empty_cache()
    return n


@contextlib.contextmanager
def enabled(flag=True):
    old = STATE["on"]; STATE["on"] = flag
    try:
        yield
    finally:
        STATE["on"] = old
