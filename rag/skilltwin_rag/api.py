"""HTTP API for the simulator and dashboard teams.

Run:  uvicorn skilltwin_rag.api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config, nli
from .assess import assess, list_units, load_unit
from .feedback import feedback, verify_text
from .retrieve import search_curriculum

app = FastAPI(title="SkillTwin AI – Skill Readiness Engine (RAG + verification)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_ready = {"models": False}


@app.on_event("startup")
def _warm_up() -> None:
    def work():
        nli.score_pairs([("warm up", "warm up")])
        search_curriculum("warm up", k=1)
        _ready["models"] = True
    threading.Thread(target=work, daemon=True).start()


class LogEntry(BaseModel):
    id: str | None = None
    t: str | None = Field(None, description="ISO timestamp from the simulator")
    task: str | None = None
    type: Literal["action", "record", "claim", "hint"] = "action"
    name: str | None = None
    value: Any = None
    text: str | None = None


class AssessRequest(BaseModel):
    unit_id: str
    log: list[LogEntry]
    audience: Literal["student", "teacher"] = "student"
    student_id: str | None = None


class FeedbackRequest(AssessRequest):
    lang: Literal["en", "ar"] = "en"
    requirement_ids: list[str] | None = None
    max_items: int = 3


class RetrieveRequest(BaseModel):
    query: str
    unit_id: str | None = None
    kinds: list[str] | None = None
    k: int = 3


class VerifyRequest(BaseModel):
    text: str
    unit_id: str


class ClassRequest(BaseModel):
    unit_id: str
    reports: list[dict]


def _log(entries: list[LogEntry]) -> list[dict]:
    return [e.model_dump(exclude_none=True) for e in entries]


def _unit_or_404(unit_id: str) -> dict:
    try:
        return load_unit(unit_id)
    except KeyError:
        raise HTTPException(404, f"unknown unit {unit_id}")


@app.get("/", include_in_schema=False)
@app.get("/demo", include_in_schema=False)
def demo():
    """A small page to try the engine with the sample logs."""
    return HTMLResponse((Path(__file__).parent / "demo.html").read_text(encoding="utf-8"))


@app.get("/examples")
def examples():
    """Sample Action Logs (data/examples) for trying the API."""
    out = {}
    for p in sorted((config.DATA / "examples").glob("*.json")):
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


@app.get("/health")
def health():
    return {"ok": True, "models_ready": _ready["models"], "gemini_key": bool(config.GEMINI_API_KEY),
            "nli_model": config.NLI_MODEL, "tau_e": config.TAU_ENTAIL, "tau_c": config.TAU_CONTRA}


@app.get("/units")
def units():
    return list_units()


@app.get("/units/{unit_id}")
def unit(unit_id: str):
    """Scenario, tasks, skills, requirements, hints and exercises (no answer keys)."""
    u = _unit_or_404(unit_id)
    reqs = [{k: r[k] for k in ("id", "criterion", "skill", "en", "ar")} | {"hints": r.get("hints", [])}
            for r in u["requirements"]]
    sc = {k: v for k, v in u["scenario"].items() if k not in ("expected_links", "expected_ping_success")}
    sc["tasks"] = [{k: v for k, v in t.items() if not k.startswith("expected_")} for t in sc["tasks"]]
    return {"unit_id": u["unit_id"], "track": u["track"], "unit_title": u["unit_title"],
            "learning_aim": u["learning_aim"], "learning_aim_title": u["learning_aim_title"],
            "levels": u["levels"], "note": u["note"], "scenario": sc, "skills": u["skills"],
            "requirements": reqs, "exercises": u.get("exercises", [])}


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    return search_curriculum(req.query, req.unit_id, req.kinds, k=req.k)


@app.post("/assess")
def assess_endpoint(req: AssessRequest):
    _unit_or_404(req.unit_id)
    rep = assess(req.unit_id, _log(req.log), audience=req.audience)
    rep["student_id"] = req.student_id
    return rep


@app.post("/feedback")
def feedback_endpoint(req: FeedbackRequest):
    _unit_or_404(req.unit_id)
    log = _log(req.log)
    rep = assess(req.unit_id, log, audience="student")
    return {"practice_level": rep["practice_level"], "skills": rep["skills"],
            "items": feedback(req.unit_id, rep, log, req.lang, req.requirement_ids, req.max_items)}


@app.post("/verify")
def verify_endpoint(req: VerifyRequest):
    """Check any text sentence by sentence against the unit's curriculum (guardrail demo)."""
    _unit_or_404(req.unit_id)
    return verify_text(req.text, req.unit_id)


@app.post("/class-summary")
def class_summary(req: ClassRequest):
    """Aggregate teacher-dashboard data from many /assess reports of one unit."""
    u = _unit_or_404(req.unit_id)
    levels = Counter(r.get("practice_level") for r in req.reports)
    heat = defaultdict(Counter)
    review = []
    for r in req.reports:
        for q in r.get("requirements", []):
            heat[q["id"]][q["status"]] += 1
            if q.get("needs_teacher_review"):
                review.append({"student_id": r.get("student_id"), "requirement_id": q["id"]})
    n = max(len(req.reports), 1)
    by_req = {r["id"]: r for r in u["requirements"]}
    rows = []
    for rid, c in heat.items():
        unmet = c["PARTIAL"] + c["CONTRADICTED"]
        rows.append({"requirement_id": rid, "criterion": by_req[rid]["criterion"], "skill": by_req[rid]["skill"],
                     "description": {"en": by_req[rid]["en"], "ar": by_req[rid]["ar"]},
                     "verified": c["VERIFIED"], "partial": c["PARTIAL"], "contradicted": c["CONTRADICTED"],
                     "unmet_share": round(unmet / n, 2)})
    rows.sort(key=lambda x: (-x["unmet_share"], -x["contradicted"]))
    focus = rows[0] if rows and rows[0]["unmet_share"] > 0 else None
    skill_names = {s["id"]: s for s in u["skills"]}
    rec = None
    if focus:
        sk = skill_names[focus["skill"]]
        rec = {"skill": sk, "requirement_id": focus["requirement_id"], "unmet_share": focus["unmet_share"],
               "en": f"{round(focus['unmet_share'] * 100)}% of students have not met \"{focus['description']['en']}\" yet. "
                     f"Suggested focus for the next lesson: {sk['en'].lower()}.",
               "ar": f"{round(focus['unmet_share'] * 100)}% من الطلاب لم يحققوا بعد: \"{focus['description']['ar']}\". "
                     f"المقترح للحصة القادمة: التركيز على {sk['ar']}."}
    return {"unit_id": req.unit_id, "students": len(req.reports), "practice_levels": dict(levels),
            "heatmap": rows, "next_lesson_focus": rec, "needs_teacher_review": review}
