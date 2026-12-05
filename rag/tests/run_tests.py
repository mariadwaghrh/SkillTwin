"""End-to-end checks for the SkillTwin RAG engine. Run: python tests/run_tests.py"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from skilltwin_rag import nli  # noqa: E402
from skilltwin_rag import feedback as fb  # noqa: E402
from skilltwin_rag.assess import assess, line_text, load_unit, normalise_log  # noqa: E402
from skilltwin_rag.retrieve import search_curriculum  # noqa: E402

results = []


def check(name, ok, info=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))


def example(name):
    return json.loads((ROOT / "data" / "examples" / f"{name}.json").read_text(encoding="utf-8"))


t0 = time.time()
check("NLI labels read from checkpoint", set(nli.label_map().values()) == nli.EXPECTED_LABELS)

hit = search_curriculum("how do I calculate the break-even point", "bus_u3", k=3)
check("retrieval finds break-even content", any(h.get("code") == "B2" for h in hit), [h["id"] for h in hit])
hit = search_curriculum("كيف أفحص الاتصال بين الأجهزة", "it_u4", k=3)
check("Arabic query finds network testing content", any(h.get("code") in ("C2", "B4") for h in hit), [h["id"] for h in hit])

EXPECT = {
    "net_good": ("D", {}), "net_mistakes": ("U", {"R2": "CONTRADICTED", "R5": "CONTRADICTED"}),
    "it_excellent": ("D", {}), "it_sloppy": ("U", {"R2": "CONTRADICTED"}), "it_gaming": ("U", {"R1": "PARTIAL"}),
    "bus_good": ("D", {}), "bus_mistakes": ("U", {"R3": "CONTRADICTED", "R7": "CONTRADICTED"}),
}
reports = {}
for name, (level, req_status) in EXPECT.items():
    ex = example(name)
    rep = assess(ex["unit_id"], ex["log"], audience="teacher")
    reports[name] = (ex, rep)
    check(f"{name}: practice level {level}", rep["practice_level"] == level, rep["practice_level"])
    got = {r["id"]: r["status"] for r in rep["requirements"]}
    for rid, st in req_status.items():
        check(f"{name}: {rid} is {st}", got[rid] == st, got[rid])
    check(f"{name}: every quoted line is verbatim", rep["integrity"]["quotes_verified"])
    log = {e["id"]: e for e in normalise_log(ex["log"])}
    check(f"{name}: evidence ids exist", all(ev["log_id"] in log and ev["text"] == line_text(log[ev["log_id"]])
                                            for r in rep["requirements"] for ev in r["evidence"]))

# An attempt with no written explanations must not crash the NLI checks.
no_claims = [{"type": "action", "task": "NET1", "name": "connect"},
             {"type": "record", "task": "NET1", "name": "topology", "value": [["Router", "Switch"]]}]
try:
    rep = assess("it_u4", no_claims)
    nli_reqs = [r for r in rep["requirements"] if r["method"] == "nli"]
    check("attempt without claims: NLI requirements are PARTIAL, no crash",
          rep["practice_level"] == "U" and all(r["status"] == "PARTIAL" for r in nli_reqs))
except Exception as exc:
    check("attempt without claims: NLI requirements are PARTIAL, no crash", False, repr(exc))

# Student view never reveals expected answers.
ex = example("bus_mistakes")
student = assess("bus_u3", ex["log"], audience="student")
check("student report hides expected values",
      all("expected" not in json.dumps(r["details"]) for r in student["requirements"]))

# Guardrail on hand-written "generated" sentences.
unit = load_unit("bus_u3")
log = normalise_log(ex["log"])
req = next(r for r in unit["requirements"] if r["id"] == "R3")
rr = next(r for r in student["requirements"] if r["id"] == "R3")
bundle = fb.gather_sources("bus_u3", req, rr, log, "Pass")
cases = [
    ("The unit content includes calculating the break-even point using the break-even formula.",
     "محتوى الوحدة يشمل حساب نقطة التعادل باستخدام معادلة التعادل.", True),
    ("Your log shows that you recorded a break-even point of 120 cups per month.",
     "سجلك يبيّن أنك سجّلت نقطة التعادل 120 كوبًا في الشهر.", True),
    ("The correct break-even point is 200 cups.", "نقطة التعادل الصحيحة 200 كوب.", False),
    ("Pearson requires break-even charts to be drawn in red ink.", "تطلب بيرسون رسم المخطط بالحبر الأحمر.", False),
    ("Break-even analysis is not part of this unit.", "تحليل التعادل ليس جزءا من الوحدة.", False),
]
# Each sentence cites what it relies on: curriculum tags, or the student's log line for the 120.
cite = [["S1", "S2"], list(bundle["lines"]), ["S1"], ["S2"], ["S3"]]
out = fb.guard([{"en": en, "ar": ar, "sources": c} for (en, ar, _), c in zip(cases, cite)], bundle, unit, log)
for (en, _, should_pass), o in zip(cases, out):
    check(f"guardrail {'releases' if should_pass else 'blocks'}: {en[:50]}",
          (o["status"] == "VERIFIED") == should_pass, f"{o['status']} {o['problems']} E={o['E']} C={o['C']}")

items = fb.feedback("bus_u3", student, ex["log"], lang="ar", max_items=1)
# A sentence whose number is not in the sources it cites is blocked even if it is true.
o = fb.guard([{"en": cases[1][0], "ar": cases[1][1], "sources": ["S1"]}], bundle, unit, log)[0]
check("guardrail blocks a number missing from the cited sources", o["status"] == "BLOCKED", o["problems"])

check("feedback always returns text (template when no API key)", items and items[0]["text"])

passed = sum(ok for _, ok in results)
print(f"\n{passed}/{len(results)} checks passed in {time.time() - t0:.0f}s")
sys.exit(0 if passed == len(results) else 1)
