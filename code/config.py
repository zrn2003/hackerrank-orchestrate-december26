"""Central configuration, file paths, model settings, and token pricing."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATASET_DIR = ROOT_DIR / "dataset"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

# Load root .env if present (never stored inside code/)
load_dotenv(ROOT_DIR / ".env")

MEDIA_INDEX_PATH = CACHE_DIR / "media_index.json"
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
OUTPUT_CSV_PATH = ROOT_DIR / "output.csv"

# Provider / Model configuration (env-overridable)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_API_KEY = os.getenv("LLM_API_KEY") or OPENAI_API_KEY or GEMINI_API_KEY
_raw_keys = os.getenv("GEMINI_API_KEYS") or os.getenv("LLM_API_KEYS") or ""
LLM_API_KEYS: list[str] = [k.strip() for k in _raw_keys.split(",") if k.strip()] or (
    [LLM_API_KEY] if LLM_API_KEY else []
)
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
    if (LLM_PROVIDER.lower() == "gemini" or (not OPENAI_API_KEY and GEMINI_API_KEY))
    else None
)

AGENT_MODEL = os.getenv("AGENT_MODEL", "gpt-4o-mini")
VLM_MODEL = os.getenv("VLM_MODEL", AGENT_MODEL)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", AGENT_MODEL)
AGENT_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("AGENT_FALLBACK_MODELS", AGENT_MODEL).split(",")
    if m.strip()
]

# Concurrency & retry settings
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "8"))
MAX_REPAIR_TURNS = int(os.getenv("MAX_REPAIR_TURNS", "2"))

# Approximate USD cost per 1M tokens (input, output) for usage_report.md
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o4-mini": (1.10, 4.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-4-hydrogen": (0.30, 2.50),
    "gemma-4-31b-it": (0.00, 0.00),
    "gemma-4-26b-a4b-it": (0.00, 0.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-3-flash-preview": (0.50, 3.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a given model and token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0


def extract_usage_tokens(resp: object) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) including thinking tokens when present."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    tot_tok = int(getattr(usage, "total_tokens", 0) or 0)
    out_tok = max(comp_tok, tot_tok - in_tok) if tot_tok > 0 else comp_tok
    return in_tok, out_tok
