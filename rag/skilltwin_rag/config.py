"""Central settings. Values come from environment variables or a .env file in the rag/ folder."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCES = ROOT / "sources"
KB_DIR = DATA / "kb"
UNITS_DIR = DATA / "units"
CACHE_DIR = DATA / "cache"


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# --- Generation (feedback writer) -------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_BASE = os.getenv("GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")

# --- Embeddings -------------------------------------------------------------
# "local" (default) uses a multilingual sentence-transformers model on CPU; "gemini" uses the
# API; "auto" picks gemini when a key is set. The index remembers which one built it, and
# retrieval always embeds queries with the same backend. Gemini is used for writing feedback.
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "local")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
# What to use when Gemini embeddings fail: "local" (multilingual model, ~0.5 GB RAM) or
# "lexical" (keyword search only, no model). start.sh picks "lexical" on Replit.
EMBED_FALLBACK = os.getenv("EMBED_FALLBACK", "local")
LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --- Verification (NLI guardrail) -------------------------------------------
NLI_MODEL = os.getenv("NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
# Dual thresholds. Starting values; scripts/calibrate.py proposes tuned ones.
TAU_ENTAIL = float(os.getenv("TAU_ENTAIL", "0.70"))
TAU_CONTRA = float(os.getenv("TAU_CONTRA", "0.70"))
TOP_K = int(os.getenv("TOP_K", "3"))

# DEMO_MODE=1 serves feedback from data/cache when the API is unavailable.
DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"
