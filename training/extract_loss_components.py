"""Extract v23 label / role / combined loss at every evaluation step from training_log.txt.
combined = 0.35 * label_loss + 0.65 * roles_loss (full_scale_train.py, --label-loss-alpha 0.35).
train_* = mean over the 160 micro-batches (20 optimizer steps) logged at that step;
val_*   = the 100-window validation subset evaluated every 100 steps (--eval-subset-size 100; val_combined = eval_loss);
final_full_val = post-training evaluation on all 2,290 validation windows with the best checkpoint (1200) reloaded
                 (load_best_model_at_end=True). For resumed segments the last occurrence of a step is kept.
The Hugging Face 'loss' lines are 8x the combined loss (summed over 8 gradient-accumulation steps) and are not used.
usage: extract_loss_components.py   -> writes v23_loss_components.json"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import re, json
from pathlib import Path
HERE = __import__("paths").TRAINING / "output"   # --output-dir of qlora_trainer.py
L = open(HERE / "training_log.txt", encoding="utf-8", errors="replace").read().splitlines()
comp = re.compile(r"\[component losses @ step (\d+), mean over (\d+) micro-batches.*?label_loss=([\d.]+) .*?roles_loss=([\d.]+) .*?combined_loss=([\d.]+)")
train, val, epoch, final = {}, {}, {}, None
for i, l in enumerate(L):
    m = comp.search(l)
    if not m:
        continue
    s, n = int(m[1]), int(m[2]); v = {"label": float(m[3]), "role": float(m[4]), "combined": float(m[5])}
    nxt = L[i + 1] if i + 1 < len(L) else ""
    if "eval_loss" in nxt:
        if n == 2290:
            final = v
        else:
            val[s] = v; epoch[s] = float(re.search(r"'epoch': '([\d.]+)'", nxt)[1])
    else:
        train[s] = v
rows = [{"step": s, "epoch": epoch[s], **{f"train_{k}": round(x, 4) for k, x in train[s].items()},
         **{f"val_{k}": round(x, 4) for k, x in val[s].items()}} for s in sorted(val)]
best = min(rows, key=lambda r: r["val_combined"])
out = {"loss_formula": "combined = 0.35 * label + 0.65 * role", "eval_rows": rows, "best_step": best["step"],
       "final_full_val_best_checkpoint": {k: round(x, 4) for k, x in final.items()} if final else None}
json.dump(out, open(HERE / "v23_loss_components.json", "w"), indent=1)
for r in rows:
    print(r)
print("best", best["step"], "final full val", out["final_full_val_best_checkpoint"])
