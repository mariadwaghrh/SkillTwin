"""Vector index over the curriculum chunks, and similarity search over a student's own log lines."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache

import numpy as np

from . import config
from .embed import embed, model_name, resolve_backend
from .ingest import load_chunks


def _paths(backend: str):
    return config.KB_DIR / f"index_{backend}.npy", config.KB_DIR / f"index_{backend}.json"


def build_index(backend: str | None = None) -> dict:
    backend = resolve_backend(backend)
    chunks = load_chunks()
    # The heading context helps retrieval; the stored text stays verbatim.
    texts = [f"{c['unit_title']} | {c.get('title') or ''} | {c['text']}" for c in chunks]
    vecs = embed(texts, backend, "document")
    npy, meta = _paths(backend)
    np.save(npy, vecs)
    info = {"backend": backend, "model": model_name(backend), "dim": int(vecs.shape[1]),
            "ids": [c["id"] for c in chunks]}
    meta.write_text(json.dumps(info), encoding="utf-8")
    _load_index.cache_clear()
    return info


def _load(backend: str):
    from .nli import LOAD_LOCK
    with LOAD_LOCK:
        return _load_index(backend)


@lru_cache(maxsize=2)
def _load_index(backend: str):
    npy, meta = _paths(backend)
    if not npy.exists():
        build_index(backend)
    info = json.loads(meta.read_text(encoding="utf-8"))
    chunks = {c["id"]: c for c in load_chunks()}
    if set(info["ids"]) != set(chunks):  # knowledge base changed since the index was built
        build_index(backend)
        info = json.loads(meta.read_text(encoding="utf-8"))
    return np.load(npy), info, [chunks[i] for i in info["ids"]]


def available_backend() -> str:
    """Use the Gemini index when a key is set and it was built; otherwise the local one."""
    backend = resolve_backend()
    if backend == "gemini" and not _paths("gemini")[0].exists():
        try:
            build_index("gemini")
        except Exception:
            return config.EMBED_FALLBACK
    return backend


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to and or for in on with by is are be as at it its this that from e.g "
            "using use how what which their they will can should".split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _bm25(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    toks = [_tokens(d) for d in docs]
    n = len(toks)
    avg = sum(map(len, toks)) / max(n, 1)
    df: dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    scores = np.zeros(n, dtype=np.float32)
    for w in set(_tokens(query)):
        if w not in df:
            continue
        idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        for i, t in enumerate(toks):
            f = t.count(w)
            if f:
                scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
    return scores


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


def search_curriculum(query: str, unit_id: str | None = None, kinds: list[str] | None = None,
                      learning_aim: str | None = None, k: int = config.TOP_K,
                      lexical_weight: float = 0.4) -> list[dict]:
    """Hybrid search: dense similarity (works across Arabic and English) plus BM25 keyword match.

    If the embedding model or API is unavailable (no key, network error, rate limit), it falls
    back to keyword search alone, so the engine keeps working during a demo."""
    dense = None
    try:
        backend = available_backend()
        if backend == "lexical":
            raise RuntimeError("lexical only")
        vecs, info, chunks = _load(backend)
    except Exception:
        chunks = load_chunks()
    keep = [i for i, c in enumerate(chunks)
            if (not unit_id or c["unit_id"] == unit_id)
            and (not kinds or c["kind"] in kinds)
            and (not learning_aim or c.get("learning_aim") in (None, learning_aim))]
    if not keep:
        return []
    if "vecs" in locals():
        try:
            q = embed([query], backend, "query")[0]
            dense = vecs[keep] @ q
        except Exception:
            dense = None
    lexical = _bm25(query, [chunks[i]["text"] for i in keep])
    if dense is None:
        combined = _minmax(lexical)
    else:
        w = lexical_weight if lexical.max() > 0 else 0.0
        combined = (1 - w) * _minmax(dense) + w * _minmax(lexical)
    order = np.argsort(-combined, kind="stable")[:k]
    return [{**chunks[keep[i]], "score": round(float(combined[i]), 4),
             "retrieval": "hybrid" if dense is not None else "keyword_fallback"} for i in order]


def chunk_by_code(unit_id: str, code: str, kind: str = "criterion") -> dict | None:
    for c in load_chunks():
        if c["unit_id"] == unit_id and c["kind"] == kind and c.get("code") == code:
            return c
    return None


def guidance_for(unit_id: str, aim: str, level: str) -> dict | None:
    for c in load_chunks():
        aims = (c.get("meta") or {}).get("learning_aims") or [c.get("learning_aim")]
        if c["unit_id"] == unit_id and c["kind"] == "guidance" and aim in aims \
                and c.get("level") == level:
            return c
    return None


def search_lines(query: str, lines: list[dict], k: int = config.TOP_K) -> list[dict]:
    """Rank a student's log lines (each with 'id' and 'text') by similarity to the query."""
    if not lines:
        return []
    try:
        backend = available_backend()
        if backend == "lexical":
            raise RuntimeError("lexical only")
        vecs = embed([l["text"] for l in lines], backend, "document")
        q = embed([query], backend, "query")[0]
        scores = vecs @ q
    except Exception:
        # Embedding unavailable: keyword match cannot rank Arabic lines against an English query,
        # so keep more lines (the NLI step still decides), ranked by keywords then recency.
        scores = _bm25(query, [l["text"] for l in lines]) + np.linspace(0, 1e-3, len(lines))
        k = max(k, 8)
    order = np.argsort(-scores)[:k]
    return [{**lines[i], "score": round(float(scores[i]), 4)} for i in order]
