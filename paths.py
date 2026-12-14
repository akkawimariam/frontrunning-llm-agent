"""Central path configuration for the repository.

Every script imports this module (directly or through ``_bootstrap``) instead of
hard-coding locations. All locations can be overridden with environment
variables (see ``.env.example``); the defaults keep everything inside the
repository checkout.

Layout of the defaults
----------------------
REPO        the repository root (this file's folder)
DATA        unpacked ``data/training_windows.zip`` (train/val/test windows)
MODELS      trained artefacts: ``adapter/`` (LoRA, from training/train_qlora.py), ``role_resolver/``
WORK        everything a run produces or caches: model outputs, receipts,
            RPC recordings, feedback-loop cycle state, mining outputs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# ---------------------------------------------------------------- inputs
DATA = _env_path("FRL_DATA_DIR", REPO / "data" / "training_windows")
TRAIN_FILE = DATA / "train_raft.json"
VAL_FILE = DATA / "val_raft.json"
TEST_FILE = DATA / "test_raft.json"
# fixed stratified 225-window VALIDATION subset (25 per class) that gates the learned rule texts (Section 4.4.2);
# ids in windows/splits/val_subset_225_ids.txt, built by agent/feedback/gate_rule_texts.py
VAL_SUBSET_225 = DATA / "val_raft_strat225_std.json"
# tier-3 worked examples are drawn from the TRAIN split only
EXAMPLE_STORE = TRAIN_FILE

MODELS = _env_path("FRL_MODELS_DIR", REPO / "models")
ADAPTER = _env_path("FRL_ADAPTER_DIR", MODELS / "adapter")
ROLE_RESOLVER_DIR = MODELS / "role_resolver"
ROLE_RESOLVER_PKL = ROLE_RESOLVER_DIR / "role_resolver_v1.pkl"
ROLE_RESOLVER_PARAMS = ROLE_RESOLVER_DIR / "role_resolver_v1_params.json"
BASE_MODEL_ID = os.environ.get("FRL_BASE_MODEL", "meta-llama/Llama-3.2-3B-Instruct")

KNOWLEDGE_BASE = REPO / "rag" / "knowledge_base"
# rule texts learned in the feedback loop (Section 4.4.2)
RULE_TEXTS_FINAL = KNOWLEDGE_BASE / "learned_rule_texts.json"           # the 6 retained texts (cycles C1 and C2)
RULE_EXAMPLES_EMPTY = KNOWLEDGE_BASE / "learned_rule_examples.json"      # empty list: no examples were learned

RULES_DIR = REPO / "agent" / "rules"
GUARD_RULES_REPLAY = RULES_DIR / "guard_rules_replay.json"   # 8 rules (replay agent)
GUARD_RULES_FINAL = RULES_DIR / "guard_rules.json"           # 21 rules (final agent: 8 replay + 13 live)
L7_LENDING_ADDRS = RULES_DIR / "l7_lending_addrs.json"       # used by the auditor

REFERENCE = REPO / "mining" / "reference"
ORACLE_DESCRIPTIONS = REFERENCE / "oracle_contract_descriptions.json"
ASSET_SYMBOLS = REFERENCE / "asset_address_symbols.json"

SPLITS_DIR = REPO / "windows" / "splits"

# ---------------------------------------------------------------- outputs and caches
WORK = _env_path("FRL_WORK_DIR", REPO / "work")
RESULTS = WORK / "results"
MODEL_OUTPUTS = WORK / "model_outputs"      # *_raw.jsonl generations of the model (evaluate_model.py)
RECEIPTS = WORK / "receipts"                # receipt caches used by the log tool on test/val windows
RECORDINGS = WORK / "recordings"            # recorded mainnet RPC responses for replay (Section 5.3)
FEEDBACK_REPLAY = WORK / "feedback" / "replay"
FEEDBACK_LIVE = WORK / "feedback" / "live"
REALTIME = WORK / "realtime"
MINING = WORK / "mining"
DATASET = WORK / "dataset"
HEURISTICS = WORK / "heuristics"
VALIDATION = WORK / "validation"
WINDOWS_WORK = WORK / "windows"
TRAINING = WORK / "training"
FIGURES = WORK / "figures"
LOGS = WORK / "logs"

# receipt caches (built by agent/log_tool.py fetch helpers; RPC dumps are not shipped)
TEST_RECEIPTS = RECEIPTS / "test_l67_receipts.jsonl"
VAL_RECEIPTS = RECEIPTS / "receipts_val_l67.jsonl"
BENIGN_LIQ_RECEIPTS = RECEIPTS / "receipts_benign_liq.jsonl"
# receipts of further val/test windows that the model answers with L6/L7 at tier 3; always read by the log tool
LABELLED_EXTRA_RECEIPTS = RECEIPTS / "receipts_labelled_extra.jsonl"

# stored outputs of the reported runs (tracked in the repository): model generations, receipts of the liquidation
# windows, feedback-loop records and the scored results. See results/README.md.
STORED = REPO / "results"
STORED_OUTPUTS = STORED / "model_outputs"
STORED_SCORES = STORED / "scores"
STORED_RECORDS = STORED / "feedback_records"
STORED_REALTIME = STORED / "realtime"


for _d in (RESULTS, MODEL_OUTPUTS, RECEIPTS, RECORDINGS, FEEDBACK_REPLAY, FEEDBACK_LIVE, REALTIME, LOGS):
    _d.mkdir(parents=True, exist_ok=True)   # work/ is git-ignored; the original scripts expect these folders to exist


def rpc_url(required: bool = True) -> str:
    """Archive-node JSON-RPC endpoint (Google Cloud Blockchain RPC in the paper)."""
    url = os.environ.get("ETH_RPC_URL", "")
    if required and not url:
        raise RuntimeError("Set ETH_RPC_URL (see .env.example) to an Ethereum mainnet archive-node RPC endpoint.")
    return url


def logs_rpc_url(required: bool = True) -> str:
    """Endpoint used for eth_getLogs event scans (Ankr in the paper); falls back to ETH_RPC_URL."""
    url = os.environ.get("ETH_LOGS_RPC_URL") or os.environ.get("ETH_RPC_URL", "")
    if required and not url:
        raise RuntimeError("Set ETH_LOGS_RPC_URL or ETH_RPC_URL (see .env.example).")
    return url


SECTION_DIRS = ["common", "mining", "dataset", "heuristics", "validation", "validation/ordinary",
                "validation/chain_checks", "rag", "windows", "windows/steps", "training", "agent",
                "agent/feedback", "evaluation", "evaluation/receipts", "evaluation/baselines", "figures"]


def add_to_sys_path() -> None:
    """Put the repository root and every section folder on sys.path.

    Module names are unique across the repository, so scripts import each
    other by plain module name, exactly as in the original code.
    """
    for p in [REPO] + [REPO / d for d in SECTION_DIRS]:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def unpack_receipts() -> None:
    """Unpack the shipped receipt caches (results/receipts/*.jsonl.gz) into work/receipts if they are not there."""
    import gzip
    import shutil
    for f in (TEST_RECEIPTS, VAL_RECEIPTS, BENIGN_LIQ_RECEIPTS, LABELLED_EXTRA_RECEIPTS):
        src = STORED / "receipts" / (f.name + ".gz")
        if not f.exists() and src.exists():
            with gzip.open(src, "rb") as a, open(f, "wb") as b:
                shutil.copyfileobj(a, b)


def score_file(name: str) -> Path:
    """work/results/<name> if it was recomputed, otherwise the shipped results/scores/<name>."""
    p = RESULTS / name
    return p if p.exists() else STORED_SCORES / name


def ensure(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
