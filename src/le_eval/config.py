"""Central configuration: paths, settings and secrets (loaded from .env).

Secrets are NEVER hard-coded. Copy .env.example to .env and fill in the values.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# ---- folders -------------------------------------------------------------
DATA = ROOT / "data"
RAW = ROOT / "raw_responses"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
for _d in (DATA, RAW, RESULTS, CACHE):
    _d.mkdir(exist_ok=True)

# ---- important files -----------------------------------------------------
DOCUMENTS_CSV = DATA / "documents.csv"            # list shared by XYZ Inc.
DOC_INVENTORY = DATA / "doc_inventory.csv"        # created by 02_inventory_documents.py
TEXT_DIR = DATA / "extracted_text"                # created by 02 (git-ignored)
MANUAL_QUESTIONS = DATA / "manual_questions.json"
ROBUSTNESS_VARIANTS = DATA / "robustness_variants.json"
TESTSET_JSON = DATA / "testset.json"              # FINAL test set (deliverable)
TESTSET_CSV = DATA / "testset.csv"
ENDPOINT_LOG = RAW / "endpoint_calls.jsonl"       # every endpoint call (deliverable)
REQUEST_COUNTER = RAW / "request_counter.json"
TESTSET_RESPONSES = RAW / "testset_responses.jsonl"

# ---- endpoint rules from the assignment ----------------------------------
MAX_PARALLEL = 2            # "at most 2-3 requests in parallel"
REQUEST_BUDGET = 950        # hard stop below the ~1,000 limit
RETRY_STATUSES = {429, 502, 503, 504}
RETRY_WAITS = (5, 15, 30)   # seconds; never retry in a tight loop
TIMEOUT_S = 120


def env(name: str, required: bool = True, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(
            f"Missing environment variable {name}. Copy .env.example to .env and fill it in."
        )
    return value


def endpoint_settings() -> tuple[str, str]:
    base = env("ENDPOINT_BASE_URL").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base, env("ENDPOINT_API_KEY")


def lehmus_settings() -> dict:
    return {
        "base_url": env("LEHMUS_BASE_URL"),
        "api_key": env("LEHMUS_API_KEY"),
        "big": env("LEHMUS_BIG_MODEL", default="azsydsttjnlbfjbgqnwd"),     # GPT OSS 120B
        "fast": env("LEHMUS_FAST_MODEL", default="wnofibsjlomanbprgbdp"),   # Gemma4 26B MoE
        "embed": env("LEHMUS_EMBED_MODEL", default="sxnzyzvwqxurdogkfxoe"),
    }
