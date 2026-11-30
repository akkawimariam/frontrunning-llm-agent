"""Run one pipeline step as its own process (same interpreter, repository root as working directory).

The entry points of each paper section (e.g. dataset/build_unified_dataset.py) call the original step
scripts through this helper, so every step runs exactly as it did when the paper's results were produced.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(script: str, *args: str, env: dict = None) -> None:
    """script: path relative to the repository root, e.g. 'dataset/merge_datasets.py'."""
    cmd = [sys.executable, "-u", str(REPO / script), *[str(a) for a in args]]
    print(f"\n>>> {' '.join(cmd[2:])}", flush=True)
    import os
    full_env = dict(os.environ, **(env or {}))
    r = subprocess.run(cmd, cwd=str(REPO), env=full_env)
    if r.returncode != 0:
        raise SystemExit(f"step failed ({r.returncode}): {script}")


def dispatch(steps: dict, doc: str) -> None:
    """Minimal CLI: `python <entry>.py <step> [args...]`, `all` runs the steps marked for it in order."""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(doc)
        print("steps:")
        for name, (script, _args, in_all, note) in steps.items():
            print(f"  {name:28s} {script:48s} {'[all]' if in_all else '     '} {note}")
        return
    name, extra = sys.argv[1], sys.argv[2:]
    if name == "all":
        for n, (script, args, in_all, _note) in steps.items():
            if in_all:
                run(script, *args)
        return
    if name not in steps:
        raise SystemExit(f"unknown step {name!r}; run with --help")
    script, args, _in_all, _note = steps[name]
    run(script, *(extra or args))
