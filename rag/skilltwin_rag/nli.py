"""NLI cross-encoder with a dual-threshold decision rule (same design as the TrustMed guardrail).

For each (premise, hypothesis) pair the model gives entailment / neutral / contradiction
confidence scores. Scores are aggregated over the candidate premises with max, then:

    C >= tau_c              -> CONTRADICTED
    C <  tau_c, E >= tau_e  -> VERIFIED
    otherwise               -> PARTIAL   (insufficient evidence)
"""
from __future__ import annotations

import re
import threading
from functools import lru_cache

from . import config

EXPECTED_LABELS = {"entailment", "neutral", "contradiction"}
# Model loading is not thread-safe (the API warms up in a background thread while requests can
# already arrive), so every load goes through this lock.
LOAD_LOCK = threading.RLock()


def _model():
    with LOAD_LOCK:
        return _load_model()


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
    # The checkpoint is stored in float16; on a CPU that is ~15x slower, so force float32.
    model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL, dtype=torch.float32)
    model.eval()
    # Never assume the class order: read it from the checkpoint and check the names.
    id2label = {int(i): l.lower() for i, l in model.config.id2label.items()}
    if set(id2label.values()) != EXPECTED_LABELS:
        raise RuntimeError(f"Unexpected NLI labels {id2label}; refusing to run.")
    return tok, model, id2label


def label_map() -> dict[int, str]:
    return _model()[2]


def score_pairs(pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict[str, float]]:
    """Return {'entailment','neutral','contradiction'} scores for each (premise, hypothesis)."""
    if not pairs:
        return []
    import torch

    tok, model, id2label = _model()
    out: list[dict[str, float]] = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        enc = tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                  max_length=320, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).tolist()
        for row in probs:
            out.append({id2label[j]: round(float(p), 4) for j, p in enumerate(row)})
    return out


def decide(entail: float, contra: float, tau_e: float | None = None, tau_c: float | None = None) -> str:
    tau_e = config.TAU_ENTAIL if tau_e is None else tau_e
    tau_c = config.TAU_CONTRA if tau_c is None else tau_c
    if contra >= tau_c:
        return "CONTRADICTED"
    if entail >= tau_e:
        return "VERIFIED"
    return "PARTIAL"


_ARABIC = re.compile(r"[؀-ۿ]")


def language(text: str) -> str:
    """'ar' when most letters are Arabic, else 'en'. Cross-lingual NLI is unreliable, so each
    premise is checked against a hypothesis written in its own language."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    ar = sum(1 for c in letters if _ARABIC.match(c))
    return "ar" if ar / len(letters) >= 0.5 else "en"


def check(hypothesis: str | dict, premises: list[dict], precedence: str = "contradiction") -> dict:
    """Check one hypothesis against candidate premises (each: {'id','text', ...}).

    hypothesis may be a plain string or {'en': '...', 'ar': '...'}; each premise is paired with
    the version in its own language. Returns the decision, the max scores, the premise behind
    each max, and every pair's scores.
    """
    if not premises:
        return {"status": "PARTIAL", "conflict": False, "precedence": precedence, "E": 0.0, "C": 0.0,
                "best_entail": None, "best_contra": None,
                "pairs": [], "thresholds": {"tau_e": config.TAU_ENTAIL, "tau_c": config.TAU_CONTRA}}
    if isinstance(hypothesis, str):
        hyp_for = lambda text: hypothesis
    else:
        hyp_for = lambda text: hypothesis.get(language(text)) or hypothesis.get("en") or next(iter(hypothesis.values()))
    hyps = [hyp_for(p["text"]) for p in premises]
    scores = score_pairs([(p["text"], h) for p, h in zip(premises, hyps)])
    pairs = [{"id": p["id"], "text": p["text"], "hypothesis": h, "E": s["entailment"], "N": s["neutral"],
              "C": s["contradiction"]} for p, h, s in zip(premises, hyps, scores)]
    be = max(pairs, key=lambda x: x["E"])
    bc = max(pairs, key=lambda x: x["C"])
    conflict = (be["E"] >= config.TAU_ENTAIL and bc["C"] >= config.TAU_CONTRA and be["id"] != bc["id"])
    if precedence == "entailment" and be["E"] >= config.TAU_ENTAIL:
        # Student evidence: one line that clearly supports the requirement is enough, even if a
        # different line reads as contradictory (often an unrelated sentence misread by the
        # model). The conflict is flagged so the teacher can look at it.
        status = "VERIFIED"
    else:
        # Generated text (feedback guardrail): any contradiction blocks the sentence.
        status = decide(be["E"], bc["C"])
    return {
        "status": status, "conflict": conflict, "precedence": precedence,
        "E": be["E"], "C": bc["C"],
        "best_entail": {"id": be["id"], "text": be["text"]},
        "best_contra": {"id": bc["id"], "text": bc["text"]},
        "pairs": pairs,
        "thresholds": {"tau_e": config.TAU_ENTAIL, "tau_c": config.TAU_CONTRA},
    }
