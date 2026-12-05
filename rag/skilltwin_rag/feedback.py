"""Grounded feedback (RAG) with a claim-level verification guardrail.

For each requirement the student has not met yet:
  1. retrieve the official criterion, the assessment guidance and the closest unit-content
     passages, plus the student's own log lines and the rule engine's findings;
  2. ask Gemini to write 2-4 short sentences using only those sources, citing a tag per sentence;
  3. check every sentence before release: cited tags must exist, numbers must appear in the
     cited sources, no sentence may reveal an answer the student still has to work out, and
     the NLI cross-encoder must find each sentence entailed (and not contradicted) by its sources;
  4. if any sentence fails, the generated text is withheld and the team's reviewed template is
     shown instead. Nothing generated ever changes a status or the practice level.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

import requests

from . import config, nli
from .assess import derived_values, line_text, load_unit, normalise_log
from .retrieve import chunk_by_code, guidance_for, search_curriculum

_SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+")
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if len(s.strip()) > 2]


def _passages(text: str, kind: str = "content") -> list[str]:
    """Split a curriculum chunk into short passages the NLI model can read well. Content bullets
    are noun phrases ("Calculating the break-even point ..."), so they get a lead-in that turns
    them into a statement the model can judge."""
    lead = {"content": "The unit content includes ", "criterion": "", "guidance": ""}.get(kind, "")
    parts = re.split(r"(?<=[.;:])\s+| - | • ", text)
    out = [p.strip(" -•") for p in parts if len(p.strip(" -•").split()) >= 3]
    out = out or [text]
    if lead:
        out = [lead + p[0].lower() + p[1:] if p else p for p in out]
    return out


def nli_text(e: dict, labels: dict | None = None) -> str:
    """A plain-English, second-person rendering of a log line for the NLI model, matching how
    feedback addresses the student. Quotes shown to people still use line_text."""
    labels = labels or {}
    t = e.get("type")
    name = labels.get(e.get("name", ""), e.get("name", "").replace("_", " "))
    if t == "claim":
        # The student writes in the first person; feedback addresses them as "you".
        text = e.get("text", "")
        for a, b in ((r"\bI am\b", "you are"), (r"\bI'm\b", "you are"), (r"\bI\b", "you"),
                     (r"\bmy\b", "your"), (r"\bme\b", "you"), (r"\bmyself\b", "yourself")):
            text = re.sub(a, b, text)
        return text[:1].upper() + text[1:]
    if t == "record":
        v = e.get("value")
        if isinstance(v, list):
            v = ", ".join("-".join(map(str, x)) if isinstance(x, list) else str(x) for x in v)
        elif isinstance(v, dict):
            v = ", ".join(f"{k}: {x}" for k, x in v.items())
        return f"You recorded {name} as {v}."
    if t == "hint":
        return f"You used hint {e.get('value')} for requirement {e['name']}."
    return f"You did the step: {name}."


_META = re.compile(r"^(?:(?:your|the)\s+(?:action\s+)?(?:log|record|records|work)\s+(?:shows|says|indicates)(?:\s+that)?"
                   r"|you\s+(?:recorded|wrote|said|noted|stated)\s+that)\s+", re.IGNORECASE)


def _claim_core(sentence: str) -> str:
    """Drop a leading 'Your log shows that' so the NLI model judges the claim itself."""
    core = _META.sub("", sentence).strip()
    return core[:1].upper() + core[1:] if core else sentence


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


# ----------------------------------------------------------------------------- sources
def gather_sources(unit_id: str, req: dict, rep_req: dict, log: list[dict], level: str) -> dict:
    unit = load_unit(unit_id)
    chunks = []
    crit = chunk_by_code(unit_id, req["criterion"])
    if crit:
        chunks.append(crit)
    aim = req["criterion"].split(".")[0][-1]
    for lv in (level, "All"):
        g = guidance_for(unit_id, aim, lv)
        if g:
            chunks.append(g)
    for h in search_curriculum(req.get("query") or req["en"], unit_id, kinds=["content", "guidance"],
                               learning_aim=aim, k=3):
        if h["id"] not in {c["id"] for c in chunks}:
            chunks.append(h)
    sources = {f"S{i}": {"chunk_id": c["id"], "kind": c["kind"], "page": c["page"], "file": c["source"],
                         "title": c.get("title"), "text": c["text"]} for i, c in enumerate(chunks[:5], 1)}

    by_id = {e["id"]: e for e in log}
    lines, lines_nli = {}, {}
    for ev in rep_req["evidence"][:4]:
        if ev["log_id"] in by_id:
            lines[ev["log_id"]] = line_text(by_id[ev["log_id"]])
            lines_nli[ev["log_id"]] = nli_text(by_id[ev["log_id"]], unit["scenario"].get("field_labels"))
    facts = {}
    fact_texts = [f"This requirement is: {req['en']}"]
    d = rep_req.get("details") or {}
    if d.get("unfinished_tasks"):
        fact_texts.append("These tasks still have missing steps: " + ", ".join(d["unfinished_tasks"]) + ".")
    if d.get("problems"):
        fact_texts.append("The rule check found these problems: " + "; ".join(d["problems"]) + ".")
    if d.get("not_passed"):
        fact_texts.append("These tests did not succeed: " + ", ".join(d["not_passed"]) + ".")
    if "violations" in d and d["violations"]:
        fact_texts.append("The log contains an unsafe step.")
    if rep_req["status"] == "PARTIAL" and not rep_req["evidence"]:
        fact_texts.append("The log has no evidence for this requirement yet.")
    for i, t in enumerate(fact_texts, 1):
        facts[f"F{i}"] = t
    return {"sources": sources, "lines": lines, "lines_nli": lines_nli, "facts": facts, "unit": unit}


# ----------------------------------------------------------------------------- generation
_SYSTEM = (
    "You are a BTEC tutor giving formative feedback to a 16-year-old student inside a practice "
    "simulator. Use ONLY the numbered sources given to you. Write 2 or 3 short sentences: "
    "(1) what the official unit expects, stated as a fact from an S source, e.g. 'The unit "
    "content includes calculating the break-even point using the break-even formula.'; "
    "(2) what the student's own log shows, addressed as 'you', from an L or F source, e.g. "
    "'You recorded a break-even point of 120 cups per month.'; "
    "(3) optionally one more fact from a source that helps the student find the gap themselves. "
    "Rules: every sentence must be a plain factual statement that its cited source states directly; "
    "no instructions, questions or advice; never use variable names such as break_even_units "
    "(say 'your break-even point'); do not give the correct answer, do not calculate values, "
    "do not write the student's explanation, and do not mention grades. "
    "For each sentence also give a faithful translation in natural Modern Standard Arabic."
)


def _prompt(req: dict, bundle: dict) -> str:
    parts = [f"Requirement the student has not met yet: {req['en']}", "", "Sources:"]
    for tag, s in bundle["sources"].items():
        parts.append(f"[{tag}] (Pearson spec, page {s['page']}) {s['text']}")
    for tag, t in bundle["facts"].items():
        parts.append(f"[{tag}] (rule engine) {t}")
    for lid, t in bundle["lines"].items():
        parts.append(f"[{lid}] (student log) {t}")
    parts.append("")
    parts.append("Return JSON: {\"sentences\": [{\"en\": str, \"ar\": str, \"sources\": [tag, ...]}]}")
    return "\n".join(parts)


def call_gemini(system: str, user: str) -> dict:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("no_api_key")
    url = f"{config.GEMINI_BASE}/models/{config.GEMINI_MODEL}:generateContent"
    schema = {"type": "OBJECT", "properties": {"sentences": {"type": "ARRAY", "items": {
        "type": "OBJECT", "properties": {"en": {"type": "STRING"}, "ar": {"type": "STRING"},
                                         "sources": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["en", "ar", "sources"]}}}, "required": ["sentences"]}
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json",
                             "responseSchema": schema},
    }
    for attempt in range(2):  # one retry for rate limits, server errors and timeouts
        try:
            r = requests.post(url, json=body, headers={"x-goog-api-key": config.GEMINI_API_KEY}, timeout=45)
            if r.status_code in (429, 500, 503) and attempt == 0:
                time.sleep(3)
                continue
            r.raise_for_status()
            break
        except requests.Timeout:
            if attempt == 1:
                raise
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


# ----------------------------------------------------------------------------- guardrail
def verify_sentence(sentence: str, premises: list[dict], contra_tags: set | None = None) -> dict:
    """Claim-level check with contradiction precedence.

    Support may come from any retrieved premise. Contradictions are counted only from premises
    the sentence is about (contra_tags: the sources it cites; citing any curriculum passage
    brings in all of them) and only in the sentence's own language, because the model misreads
    unrelated or cross-lingual pairs as contradictions."""
    if not premises:
        return {"status": "PARTIAL", "E": 0.0, "C": 0.0, "support": None}
    lang = nli.language(sentence)
    scores = nli.score_pairs([(p["text"], sentence) for p in premises])
    pairs = [{**p, "E": s["entailment"],
              "C": s["contradiction"] if nli.language(p["text"]) == lang
              and (contra_tags is None or p["tag"] in contra_tags) else 0.0}
             for p, s in zip(premises, scores)]
    be = max(pairs, key=lambda x: x["E"])
    bc = max(pairs, key=lambda x: x["C"])
    status = nli.decide(be["E"], bc["C"])
    return {"status": status, "E": be["E"], "C": bc["C"],
            "support": {"tag": be["tag"], "text": be["text"]} if status == "VERIFIED" else None,
            "contradicted_by": {"tag": bc["tag"], "text": bc["text"]} if status == "CONTRADICTED" else None}


def _leaked_answers(unit: dict, log: list[dict]) -> set[str]:
    """Numbers the student still has to work out: expected values not already in their log."""
    expected = {str(int(v)) if float(v).is_integer() else str(v)
                for v in derived_values(unit).values() if isinstance(v, (int, float))}
    in_log = set()
    for e in log:
        in_log |= _numbers(line_text(e))
    return expected - in_log


def guard(sentences: list[dict], bundle: dict, unit: dict, log: list[dict]) -> list[dict]:
    known = {**{t: s["text"] for t, s in bundle["sources"].items()}, **bundle["facts"], **bundle["lines"]}
    leaks = _leaked_answers(unit, log)
    checked = []
    for s in sentences:
        en, ar, tags = s.get("en", "").strip(), s.get("ar", "").strip(), [t.strip("[] ") for t in s.get("sources", [])]
        problems = []
        if not tags or any(t not in known for t in tags):
            problems.append("cites a source that does not exist")
        cited_text = " ".join(known.get(t, "") for t in tags)
        nums = _numbers(en)
        if nums - _numbers(cited_text):
            problems.append("contains a number not found in its sources")
        if nums & leaks:
            problems.append("reveals an answer the student has to work out")
        # Like TrustMed, each claim is paired with every retrieved passage, not only the one it
        # cites: support anywhere in the retrieved evidence counts, and so does a contradiction.
        premises = [{"tag": t, "text": p} for t, src in bundle["sources"].items()
                    for p in _passages(src["text"], src["kind"])]
        premises += [{"tag": t, "text": x} for t, x in bundle["facts"].items()]
        premises += [{"tag": t, "text": x} for t, x in bundle["lines_nli"].items()]
        if len(bundle["lines_nli"]) > 1:  # a sentence may summarise several log lines at once
            premises.append({"tag": "L*", "text": " ".join(bundle["lines_nli"].values())})
        contra = set(tags) | (set(bundle["sources"]) if any(t in bundle["sources"] for t in tags) else set())
        if any(t in bundle["lines"] for t in tags):
            contra.add("L*")
        v = (verify_sentence(_claim_core(en), premises, contra) if not problems
             else {"status": "BLOCKED", "E": None, "C": None})
        if v["status"] != "VERIFIED" and not problems:
            problems.append("not entailed by its sources" if v["status"] == "PARTIAL" else "contradicted by a source")
        # The Arabic text is shown to the student, so it must say the same as the checked English.
        ar_ok = None
        if ar and not problems:
            fwd, back = nli.score_pairs([(en, ar), (ar, en)])
            ar_ok = fwd["entailment"] >= 0.5 and back["entailment"] >= 0.5
            if not ar_ok:
                problems.append("Arabic text does not match the verified English sentence")
        checked.append({"en": en, "ar": ar, "sources": tags, "status": "VERIFIED" if not problems else "BLOCKED",
                        "problems": problems, "E": v.get("E"), "C": v.get("C"), "support": v.get("support"),
                        "arabic_consistent": ar_ok})
    return checked


# ----------------------------------------------------------------------------- public
def _cache_path(key: str):
    d = config.CACHE_DIR / "feedback"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def feedback_for(unit_id: str, report: dict, log: list[dict], requirement_id: str, lang: str = "en") -> dict:
    unit = load_unit(unit_id)
    log = normalise_log(log)
    req = next(r for r in unit["requirements"] if r["id"] == requirement_id)
    rep_req = next(r for r in report["requirements"] if r["id"] == requirement_id)
    level = next(lv for lv, codes in unit["levels"].items() if req["criterion"] in codes)
    bundle = gather_sources(unit_id, req, rep_req, log, level)
    ex_by_id = {x["id"]: x for x in unit.get("exercises", [])}
    base = {
        "requirement_id": requirement_id, "criterion": req["criterion"], "skill": req["skill"],
        "status": rep_req["status"], "lang": lang,
        "hints": [h.get(lang, h["en"]) for h in req.get("hints", [])],
        "exercises": [ex_by_id[x] for x in req.get("exercises", []) if x in ex_by_id],
        "sources": [{"tag": t, **{k: s[k] for k in ("chunk_id", "file", "page", "title")}}
                    for t, s in bundle["sources"].items()],
    }
    fallback = {**base, "origin": "template", "text": req["fallback"].get(lang, req["fallback"]["en"])}

    key = hashlib.sha256(json.dumps([unit_id, requirement_id, rep_req["status"], bundle["lines"],
                                     bundle["facts"], lang, config.GEMINI_MODEL], ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()[:24]
    cache = _cache_path(key)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    if config.DEMO_MODE and not config.GEMINI_API_KEY:
        return {**fallback, "reason": "demo mode without cached feedback"}

    try:
        gen = call_gemini(_SYSTEM, _prompt(req, bundle))
    except Exception as exc:  # no key, network error or rate limit: the reviewed template still works
        return {**fallback, "reason": f"generation unavailable ({str(exc)[:80]})"}

    try:
        checked = guard(gen.get("sentences", [])[:4], bundle, unit, log)
    except Exception as exc:  # if the guardrail cannot run, nothing generated is released
        return {**fallback, "reason": f"verification unavailable ({str(exc)[:60]})"}
    released = bool(checked) and all(c["status"] == "VERIFIED" for c in checked)
    out = {**base, "guardrail": {"sentences": checked, "released": released,
                                 "thresholds": {"tau_e": config.TAU_ENTAIL, "tau_c": config.TAU_CONTRA}}}
    if released:
        out.update(origin="generated_verified",
                   text=" ".join(c["ar"] if lang == "ar" else c["en"] for c in checked))
    else:
        out.update(origin="template", text=fallback["text"],
                   reason="generated feedback withheld by the verification guardrail")
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def feedback(unit_id: str, report: dict, log: list[dict], lang: str = "en",
             requirement_ids: list[str] | None = None, max_items: int = 3) -> list[dict]:
    order = {"CONTRADICTED": 0, "PARTIAL": 1}
    todo = [r for r in report["requirements"] if r["status"] in order
            and (not requirement_ids or r["id"] in requirement_ids)]
    todo.sort(key=lambda r: order[r["status"]])
    return [feedback_for(unit_id, report, log, r["id"], lang) for r in todo[:max_items]]


def verify_text(text: str, unit_id: str, k: int = 3) -> dict:
    """Check any text (e.g. an AI answer or a draft) sentence by sentence against the curriculum."""
    out = []
    for s in split_sentences(text):
        hits = search_curriculum(s, unit_id, k=k)
        premises = [{"tag": h["id"], "text": p} for h in hits for p in _passages(h["text"], h["kind"])]
        v = verify_sentence(s, premises)
        out.append({"sentence": s, **v, "sources": [{"chunk_id": h["id"], "page": h["page"]} for h in hits]})
    return {"unit_id": unit_id, "sentences": out,
            "all_supported": bool(out) and all(o["status"] == "VERIFIED" for o in out)}
