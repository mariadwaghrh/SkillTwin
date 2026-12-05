"""Skill-readiness assessment of a student's Action Log.

No generative model is involved here. Countable and ordered requirements are checked by rules;
free-text explanations are checked by the NLI cross-encoder against reference statements the
team wrote in advance. Every decision cites log lines whose text is checked to be verbatim.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache

from . import config, nli
from .retrieve import chunk_by_code, search_lines

VERIFIED, PARTIAL, CONTRADICTED = "VERIFIED", "PARTIAL", "CONTRADICTED"


# ----------------------------------------------------------------------------- units
@lru_cache(maxsize=8)
def load_unit(unit_id: str) -> dict:
    path = config.UNITS_DIR / f"{unit_id}.json"
    if not path.exists():
        raise KeyError(f"unknown unit {unit_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_units() -> list[dict]:
    out = []
    for p in sorted(config.UNITS_DIR.glob("*.json")):
        u = json.loads(p.read_text(encoding="utf-8"))
        out.append({"unit_id": u["unit_id"], "track": u["track"], "unit_title": u["unit_title"],
                    "learning_aim": u["learning_aim"], "scenario": u["scenario"]["title"]})
    return out


def derived_values(unit: dict) -> dict:
    """Expected numbers computed in code from the scenario data (never typed by hand)."""
    d = unit["scenario"].get("data")
    if not d or "fixed_costs_per_month" not in d:
        return {}
    fc, price, vc = d["fixed_costs_per_month"], d["price_per_unit"], d["variable_cost_per_unit"]
    sales = d["expected_sales_units"]
    contribution = price - vc
    be = fc / contribution

    def balances(inflow_shift: dict | None = None):
        bal, out = d["opening_balance"], []
        for m, units in enumerate(sales, start=1):
            inflow = units * price
            if inflow_shift:
                if m == inflow_shift["from_month"]:
                    inflow -= inflow_shift["amount"]
                if m == inflow_shift["to_month"]:
                    inflow += inflow_shift["amount"]
            bal = bal + inflow - (fc + units * vc)
            out.append(bal)
        return out

    base = balances()
    revised = balances(d.get("shock"))
    vals = {"contribution_per_unit": contribution, "break_even_units": be,
            "shortfall_months": [m for m, b in enumerate(base, 1) if b < 0],
            "below_break_even_months": [m for m, s in enumerate(sales, 1) if s < be]}
    for m, b in enumerate(base, 1):
        vals[f"closing_balance_m{m}"] = b
    for m, b in enumerate(revised, 1):
        vals[f"revised_closing_balance_m{m}"] = b
    return vals


# ----------------------------------------------------------------------------- log
def line_text(e: dict) -> str:
    """The canonical text of one log line. Evidence quotes are always produced from this."""
    task = f"[{e['task']}] " if e.get("task") else ""
    t = e.get("type")
    if t == "claim":
        return e.get("text", "")
    if t == "record":
        return f"{task}{e['name']} = {json.dumps(e.get('value'), ensure_ascii=False)}"
    if t == "hint":
        return f"{task}hint used: {e['name']} #{e.get('value')}"
    return f"{task}action: {e['name']}"


def normalise_log(log: list[dict]) -> list[dict]:
    out = []
    for i, e in enumerate(log, start=1):
        e = dict(e)
        e.setdefault("id", f"L{i}")
        e.setdefault("type", "action")
        e["_pos"] = i
        out.append(e)
    return out


def _ev(e: dict) -> dict:
    return {"log_id": e["id"], "text": line_text(e)}


def _actions(log, name=None, task=None):
    return [e for e in log if e["type"] == "action" and (name is None or e["name"] == name)
            and (task is None or e.get("task") == task)]


def _records(log, field, task=None):
    return [e for e in log if e["type"] == "record" and e["name"] == field
            and (task is None or e.get("task") == task)]


def _latest_record(log, field, task=None):
    r = _records(log, field, task)
    return r[-1] if r else None


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, (list, dict)) and not v)


def _num(v):
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _combine(statuses: list[str]) -> str:
    if not statuses:
        return PARTIAL
    if CONTRADICTED in statuses:
        return CONTRADICTED
    if all(s == VERIFIED for s in statuses):
        return VERIFIED
    return PARTIAL


# ----------------------------------------------------------------------------- rule checks
def _check(chk: dict, log: list[dict], unit: dict, derived: dict, audience: str) -> dict:
    kind = chk["type"]
    tasks = {t["id"]: t for t in unit["scenario"]["tasks"]}
    res: dict = {"method": "rule", "status": PARTIAL, "evidence": [], "details": {}}

    if kind == "tasks_completed":
        done, missing = [], {}
        for tid, t in tasks.items():
            have = {e["name"] for e in _actions(log, task=tid)}
            miss = [a for a in t["required_actions"] if a not in have]
            if miss:
                if have:
                    missing[tid] = miss
            else:
                done.append(tid)
                res["evidence"].append(_ev(_actions(log, t["required_actions"][-1], tid)[-1]))
        res["status"] = VERIFIED if len(done) >= chk["min"] else PARTIAL
        res["details"] = {"completed_tasks": done, "count": len(done), "required": chk["min"],
                          "unfinished_tasks": sorted(missing)}
        if audience == "teacher":
            res["details"]["missing_steps"] = missing

    elif kind == "no_unsafe_actions":
        violations = []
        for tid, t in tasks.items():
            for a in t.get("unsafe_actions", []):
                violations += _actions(log, a, tid)
            for act, prereq in t.get("safety_before", {}).items():
                for occ in _actions(log, act, tid):
                    before = {e["name"] for e in _actions(log, task=tid) if e["_pos"] < occ["_pos"]}
                    if any(p not in before for p in prereq):
                        violations.append(occ)
        if violations:
            res["status"] = CONTRADICTED
            res["evidence"] = [_ev(v) for v in sorted(violations, key=lambda e: e["_pos"])]
        elif _actions(log):
            res["status"] = VERIFIED
        res["details"] = {"violations": len(violations)}

    elif kind == "records_present":
        ok = [e for e in _records(log, chk["field"]) if not _empty(e.get("value"))]
        task_ids = sorted({e.get("task") for e in ok if e.get("task")})
        res["evidence"] = [_ev(e) for e in ok]
        res["status"] = VERIFIED if len(task_ids) >= chk["min_tasks"] else PARTIAL
        res["details"] = {"tasks_with_field": task_ids, "required": chk["min_tasks"]}

    elif kind == "scaled_records":
        good, off, missing = [], [], []
        for tid, t in tasks.items():
            task_ok = True
            for field, scale_key in chk["fields"].items():
                scale = unit["scenario"][scale_key]
                rec = _latest_record(log, field, tid)
                exp = t.get(f"expected_{field}")
                if rec is None or _empty(rec.get("value")):
                    task_ok = False
                    missing.append(f"{tid}.{field}")
                    continue
                res["evidence"].append(_ev(rec))
                if exp and rec["value"] in scale and abs(scale.index(rec["value"]) - scale.index(exp)) > chk["tolerance"]:
                    task_ok = False
                    off.append(f"{tid}.{field}")
            if task_ok:
                good.append(tid)
        res["status"] = VERIFIED if len(good) >= chk["min_tasks"] else PARTIAL
        res["details"] = {"tasks_ok": good, "required": chk["min_tasks"], "missing": missing,
                          "out_of_range": off}

    elif kind == "action_present":
        hits = _actions(log, chk["action"], chk.get("task"))
        res["status"] = VERIFIED if hits else PARTIAL
        res["evidence"] = [_ev(h) for h in hits[:1]]

    elif kind == "action_count":
        hits = _actions(log, chk["action"])
        task_ids = sorted({h.get("task") for h in hits if h.get("task")})
        res["status"] = VERIFIED if len(task_ids) >= chk["min_tasks"] else PARTIAL
        res["evidence"] = [_ev(h) for h in hits]
        res["details"] = {"tasks": task_ids, "required": chk["min_tasks"]}

    elif kind == "action_after":
        task = chk.get("task")
        anchors = [e for a in chk["after"] for e in _actions(log, a, task)]
        if anchors:
            last = max(e["_pos"] for e in anchors)
            later = [e for e in _actions(log, chk["action"], task) if e["_pos"] > last]
            res["status"] = VERIFIED if later else PARTIAL
            res["evidence"] = [_ev(e) for e in later[:1]]
        res["details"] = {"after_actions_found": bool(anchors)}

    elif kind == "action_before_any_task":
        plan = _actions(log, chk["action"])
        task_actions = [e for e in _actions(log) if e.get("task") in tasks]
        if plan and (not task_actions or plan[0]["_pos"] < task_actions[0]["_pos"]):
            res["status"] = VERIFIED
            res["evidence"] = [_ev(plan[0])]

    elif kind == "record_number":
        rec = _latest_record(log, chk["field"], chk.get("task"))
        expected = derived.get(chk["expected_from"]) if "expected_from" in chk else chk.get("value")
        if rec is not None and _num(rec.get("value")) is not None:
            v = _num(rec["value"])
            cmp = chk.get("compare", "eq")
            ok = (abs(v - expected) <= chk.get("tolerance", 0) if cmp == "eq"
                  else v < expected if cmp == "lt" else v > expected)
            # A wrong calculation is an incorrect step, so it counts as contradicted.
            res["status"] = VERIFIED if ok else (CONTRADICTED if cmp == "eq" else PARTIAL)
            res["evidence"] = [_ev(rec)]
            res["details"] = {"correct": ok}
        else:
            res["details"] = {"correct": None, "reason": "no value recorded"}
        if audience == "teacher":
            res["details"]["expected"] = expected

    elif kind == "record_set":
        rec = _latest_record(log, chk["field"], chk.get("task"))
        expected = sorted(derived.get(chk["expected_from"], []))
        if rec is not None and not _empty(rec.get("value")):
            val = rec["value"] if isinstance(rec["value"], list) else [rec["value"]]
            got = sorted({int(_num(x)) for x in val if _num(x) is not None})
            ok = got == expected
            res["status"] = VERIFIED if ok else CONTRADICTED
            res["evidence"] = [_ev(rec)]
            res["details"] = {"correct": ok}
        if audience == "teacher":
            res["details"]["expected"] = expected

    elif kind == "links_match":
        rec = _latest_record(log, chk["field"], chk.get("task"))
        expected = {frozenset(l) for l in unit["scenario"]["expected_links"]}
        if rec is not None and isinstance(rec.get("value"), list):
            got = {frozenset(l) for l in rec["value"] if isinstance(l, (list, tuple)) and len(l) == 2}
            missing, extra = expected - got, got - expected
            res["status"] = VERIFIED if not missing and not extra else PARTIAL
            res["evidence"] = [_ev(rec)]
            res["details"] = {"links_ok": len(expected & got), "links_required": len(expected),
                              "wrong_links": len(extra)}
            if audience == "teacher":
                res["details"]["missing"] = [sorted(l) for l in missing]
                res["details"]["extra"] = [sorted(l) for l in extra]
        else:
            res["details"] = {"reason": "no topology recorded"}

    elif kind == "ip_plan":
        rec = _latest_record(log, chk["field"], chk.get("task"))
        net = unit["scenario"]["network"]
        if rec is not None and isinstance(rec.get("value"), dict) and rec["value"]:
            ips = rec["value"]
            problems = []
            devices = [d for d in unit["scenario"]["devices"] if d != "Switch"]
            for d in devices:
                ip = str(ips.get(d, ""))
                parts = ip.split(".")
                if not ip:
                    problems.append(f"{d}: no address")
                elif not ip.startswith(net["prefix"]) or len(parts) != 4 or not parts[3].isdigit() \
                        or not 1 <= int(parts[3]) <= 254:
                    problems.append(f"{d}: outside the network")
            used = [str(v) for v in ips.values() if v]
            if len(used) != len(set(used)):
                problems.append("duplicate address")
            gw = _latest_record(log, chk["gateway_field"], chk.get("task"))
            if gw is None or str(gw.get("value")) != str(ips.get(net["gateway_device"])):
                problems.append("gateway is not the router's address")
            if gw is not None:
                res["evidence"].append(_ev(gw))
            res["evidence"].insert(0, _ev(rec))
            res["status"] = VERIFIED if not problems else CONTRADICTED
            res["details"] = {"problems": problems}
        else:
            res["details"] = {"reason": "no IP addresses recorded"}

    elif kind == "record_mapping":
        rec = _latest_record(log, chk["field"], chk.get("task"))
        keys = unit["scenario"][chk["expected_from"]]
        if rec is not None and isinstance(rec.get("value"), dict):
            ok = [k for k in keys if str(rec["value"].get(k, "")).lower() == chk["value"]]
            res["status"] = VERIFIED if len(ok) == len(keys) else PARTIAL
            res["evidence"] = [_ev(rec)]
            res["details"] = {"passed": len(ok), "required": len(keys),
                              "not_passed": [k for k in keys if k not in ok]}
        else:
            res["details"] = {"reason": "no results recorded"}

    elif kind == "all_of":
        parts = [_check(c, log, unit, derived, audience) for c in chk["checks"]]
        res["status"] = _combine([p["status"] for p in parts])
        res["evidence"] = [ev for p in parts for ev in p["evidence"]]
        res["details"] = {"parts": [{"status": p["status"], **p["details"]} for p in parts]}
        res["method"] = "rule+nli" if any(p["method"] != "rule" for p in parts) else "rule"
        res["needs_teacher_review"] = any(p.get("needs_teacher_review") for p in parts)

    elif kind in ("nli", "nli_by_choice"):
        return _check_nli(chk, log)

    else:
        raise ValueError(f"unknown check type {kind!r}")
    return res


def _claim_premises(log: list[dict], task: str | None, query: str) -> list[dict]:
    claims = [e for e in log if e["type"] == "claim" and (e.get("text") or "").strip()
              and (task is None or e.get("task") in (task, None))]
    lines = [{"id": e["id"], "text": e["text"]} for e in claims]
    if len(lines) > config.TOP_K:
        lines = search_lines(query, lines, k=config.TOP_K)  # retrieval over the student's own log
    premises = list(lines)
    if len(lines) > 1:  # also judge the retrieved lines read together
        premises.append({"id": "+".join(l["id"] for l in lines), "text": " ".join(l["text"] for l in lines)})
    return premises


def _check_nli(chk: dict, log: list[dict]) -> dict:
    task = chk.get("task")
    if chk["type"] == "nli_by_choice":
        rec = _latest_record(log, chk["field"], task)
        choice = rec.get("value") if rec else None
        hyps = [chk["hypotheses_by_choice"][choice]] if choice in chk["hypotheses_by_choice"] else []
        if not hyps:
            return {"method": "nli", "status": PARTIAL, "evidence": [],
                    "details": {"reason": "no decision chosen" if rec is None else "unknown decision"}}
        base_ev = [_ev(rec)]
        mode = "all"
    else:
        hyps, base_ev, mode = chk["hypotheses"], [], chk.get("mode", "any")

    by_id = {e["id"]: e for e in log}
    results = []
    for h in hyps:
        query = h.get("en") if isinstance(h, dict) else h
        try:
            premises = _claim_premises(log, task, query)
            r = nli.check(h, premises, precedence="entailment")
        except Exception as exc:  # verifier unavailable: never guess, hand it to the teacher
            return {"method": "nli", "status": PARTIAL, "evidence": base_ev, "needs_teacher_review": True,
                    "details": {"reason": f"verifier unavailable ({str(exc)[:60]})"}}
        results.append(r)
    statuses = [r["status"] for r in results]
    if mode == "any":
        status = VERIFIED if VERIFIED in statuses else (CONTRADICTED if CONTRADICTED in statuses else PARTIAL)
    else:
        status = _combine(statuses)

    evidence = list(base_ev)
    for r in results:
        pick = r["best_entail"] if r["status"] == VERIFIED else r["best_contra"] if r["status"] == CONTRADICTED else None
        if pick:
            for lid in pick["id"].split("+"):
                ev = _ev(by_id[lid])
                if ev not in evidence:
                    evidence.append(ev)
    return {
        "method": "nli", "status": status, "evidence": evidence,
        "needs_teacher_review": any(r["conflict"] for r in results),
        "details": {"mode": mode, "checks": [{
            "hypothesis": h, "status": r["status"], "E": r["E"], "C": r["C"], "conflict": r["conflict"],
            "pairs": [{k: p[k] for k in ("id", "E", "N", "C")} for p in r["pairs"]],
        } for h, r in zip(hyps, results)], "thresholds": results[0]["thresholds"] if results else None},
    }


# ----------------------------------------------------------------------------- report
def _skill_label(statuses: list[str]) -> str:
    if CONTRADICTED in statuses:
        return "needs_improvement"
    share = statuses.count(VERIFIED) / len(statuses)
    return "strong" if share == 1 else "developing" if share >= 0.5 else "needs_improvement"


SKILL_LABELS = {"strong": {"en": "Strong", "ar": "قوي"},
                "developing": {"en": "Developing", "ar": "قيد التطور"},
                "needs_improvement": {"en": "Needs improvement", "ar": "يحتاج تحسين"}}


def assess(unit_id: str, log: list[dict], audience: str = "student") -> dict:
    unit = load_unit(unit_id)
    log = normalise_log(log)
    derived = derived_values(unit)

    reqs = []
    for r in unit["requirements"]:
        res = _check(r["check"], log, unit, derived, audience)
        hints = [e for e in log if e["type"] == "hint" and e["name"] == r["id"]]
        reqs.append({
            "id": r["id"], "criterion": r["criterion"], "skill": r["skill"],
            "description": {"en": r["en"], "ar": r["ar"]},
            "method": res["method"], "status": res["status"], "evidence": res["evidence"],
            "details": res["details"], "hints_used": len(hints),
            "needs_teacher_review": res.get("needs_teacher_review", False),
        })

    criteria = {}
    for level, codes in unit["levels"].items():
        for code in codes:
            own = [q for q in reqs if q["criterion"] == code]
            ch = chunk_by_code(unit_id, code)
            criteria[code] = {
                "level": level, "status": _combine([q["status"] for q in own]),
                "requirements": [q["id"] for q in own],
                "official_text": ch["text"] if ch else None,
                "source": {"file": ch["source"], "page": ch["page"], "chunk_id": ch["id"]} if ch else None,
            }

    def all_ok(codes):
        return all(criteria[c]["status"] == VERIFIED for c in codes)

    lv = unit["levels"]
    practice_level = ("U" if not all_ok(lv["Pass"]) else "P" if not all_ok(lv["Merit"])
                      else "M" if not all_ok(lv["Distinction"]) else "D")

    skills = []
    for s in unit["skills"]:
        st = [q["status"] for q in reqs if q["skill"] == s["id"]]
        if not st:
            continue
        label = _skill_label(st)
        skills.append({"id": s["id"], "name": {"en": s["en"], "ar": s["ar"]}, "label": label,
                       "label_text": SKILL_LABELS[label], "verified": st.count(VERIFIED), "total": len(st)})

    ex_by_id = {x["id"]: x for x in unit.get("exercises", [])}
    rec_ids: list[str] = []
    for q in sorted(reqs, key=lambda q: {CONTRADICTED: 0, PARTIAL: 1, VERIFIED: 2}[q["status"]]):
        if q["status"] != VERIFIED:
            for x in next(r for r in unit["requirements"] if r["id"] == q["id"]).get("exercises", []):
                if x not in rec_ids:
                    rec_ids.append(x)

    # Quote integrity: every cited line must be the verbatim text of a real log line.
    by_id = {e["id"]: e for e in log}
    bad = [ev for q in reqs for ev in q["evidence"]
           if ev["log_id"] not in by_id or ev["text"] != line_text(by_id[ev["log_id"]])]

    return {
        "unit_id": unit_id, "unit_title": unit["unit_title"], "learning_aim": unit["learning_aim"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "practice_level": practice_level,
        "practice_level_note": {
            "en": f"Practice level for learning aim {unit['learning_aim']} only, calculated by the BTEC rule. Not an official BTEC grade.",
            "ar": f"مستوى تدريبي لهدف التعلم {unit['learning_aim']} فقط، محسوب بقاعدة BTEC. ليس علامة BTEC رسمية."},
        "criteria": criteria, "requirements": reqs, "skills": skills,
        "recommended_exercises": [ex_by_id[x] for x in rec_ids if x in ex_by_id],
        "integrity": {"quotes_verified": not bad, "bad_quotes": bad},
        "verifier": {"nli_model": config.NLI_MODEL, "tau_e": config.TAU_ENTAIL, "tau_c": config.TAU_CONTRA,
                     "top_k": config.TOP_K},
    }
