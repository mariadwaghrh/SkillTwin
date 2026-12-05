"""Embedding backends: Gemini API (free key) or a local multilingual model as fallback."""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import requests

from . import config


def resolve_backend(name: str | None = None) -> str:
    name = name or config.EMBED_BACKEND
    if name == "auto":
        return "gemini" if config.GEMINI_API_KEY else "local"
    return name


def _normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (v / n).astype(np.float32)


@lru_cache(maxsize=1)
def _load_local_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.LOCAL_EMBED_MODEL, device="cpu")


def _local_model():
    from .nli import LOAD_LOCK  # one lock for all model loading
    with LOAD_LOCK:
        return _load_local_model()


def _gemini_embed(texts: list[str], task: str) -> np.ndarray:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    url = f"{config.GEMINI_BASE}/models/{config.GEMINI_EMBED_MODEL}:batchEmbedContents"
    headers = {"x-goog-api-key": config.GEMINI_API_KEY, "Content-Type": "application/json"}
    out: list[list[float]] = []
    for i in range(0, len(texts), 50):
        batch = texts[i : i + 50]
        body = {"requests": [{
            "model": f"models/{config.GEMINI_EMBED_MODEL}",
            "content": {"parts": [{"text": t}]},
            "taskType": task,
            "outputDimensionality": 768,
        } for t in batch]}
        for attempt in range(4):
            r = requests.post(url, json=body, headers=headers, timeout=60)
            if r.status_code == 429 and attempt < 3:  # free-tier rate limit: back off and retry
                time.sleep(2 ** attempt * 5)
                continue
            r.raise_for_status()
            break
        out.extend(e["values"] for e in r.json()["embeddings"])
    return np.array(out, dtype=np.float32)


def embed(texts: list[str], backend: str, kind: str = "document") -> np.ndarray:
    """kind is 'document' for things being searched and 'query' for the search text."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    if backend == "gemini":
        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
        return _normalise(_gemini_embed(texts, task))
    if backend == "local":
        return _normalise(np.asarray(_local_model().encode(texts, batch_size=32), dtype=np.float32))
    raise ValueError(f"unknown embedding backend {backend!r}")


def model_name(backend: str) -> str:
    return config.GEMINI_EMBED_MODEL if backend == "gemini" else config.LOCAL_EMBED_MODEL
