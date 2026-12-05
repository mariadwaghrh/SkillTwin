# SkillTwin AI: Skill Readiness Engine (RAG + verification)

The backend that turns a student's **Action Log** from the simulator into an evidence-based skills report, and writes **curriculum-grounded feedback** that is checked sentence by sentence before the student sees it.

The simulator and dashboard teams only need the API (section 3) and the log format (section 4).

---

## 1. What is inside

| Part | File | What it does |
|---|---|---|
| Curriculum knowledge base | `skilltwin_rag/ingest.py` | Reads the official Pearson specs in `sources/` and stores every learning aim, content bullet, criterion and assessment-guidance paragraph as a chunk with unit, code, file and page (`data/kb/chunks.jsonl`). |
| Retrieval (RAG) | `skilltwin_rag/retrieve.py` | Hybrid search: dense embeddings (works across Arabic and English) plus BM25 keywords. Embeddings come from Gemini when a key is set, otherwise from a local multilingual model. It also searches the student's own log lines. |
| Rule engine | `skilltwin_rag/assess.py` | Deterministic checks: tasks completed, unsafe steps, step order, correct numbers, links, IP plan and ping results. Expected numbers are computed in code from the scenario data. |
| NLI verifier | `skilltwin_rag/nli.py` | The `mDeBERTa-v3` multilingual cross-encoder with a dual-threshold rule (τe, τc), the same design as TrustMed. The label order is read from the checkpoint, and each premise is compared with a reference statement in its own language. |
| Feedback + guardrail | `skilltwin_rag/feedback.py` | Gemini writes 2 to 4 sentences from the retrieved sources only. Every sentence is checked before release: its citations must exist, its numbers must be in its sources, it must not leak an answer, it must pass NLI support and contradiction checks, and its Arabic text must match the English. If any sentence fails, a reviewed template is shown instead. |
| API | `skilltwin_rag/api.py` | FastAPI for the simulator and dashboards. |
| Units | `data/units/*.json` | Scenario, tasks, skills, requirements (with check type and reference statements), hints, exercises and fallback feedback. |

**No generative model decides any status or level.** Gemini only writes the explanation text, and that text has to pass the guardrail.

### Units

| `unit_id` | Unit | Learning aim | Lab |
|---|---|---|---|
| `it_u4` | BTEC Intl L2 IT, Unit 4: Introduction to Computer Networking | C: Implement and test a computer network | **Main IT lab: network building** |
| `bus_u3` | BTEC Intl L3 Business, Unit 3: Business Finance | B: Financial planning tools and business risks | Mini Business lab: Café Yasmeen |
| `it_u12` | BTEC Intl L3 IT, Unit 12: IT Technical Support and Management | B: Routine support activities | Optional help-desk lab |

The requirements are training rules the team wrote from the Pearson criteria. **They are not official Pearson criteria**, and a BTEC teacher should review them.

---

## 2. Run it

```bash
pip install -r requirements.txt          # on Linux use: pip install torch --index-url https://download.pytorch.org/whl/cpu first
cp .env.example .env                     # put GEMINI_API_KEY in .env (free key from aistudio.google.com)
python scripts/fetch_sources.py          # optional: official Pearson PDFs (not in git)
python -m skilltwin_rag.ingest           # optional: rebuild data/kb/chunks.jsonl (already built)
python scripts/make_examples.py          # sample logs in data/examples/
python tests/run_tests.py                # 38 checks
uvicorn skilltwin_rag.api:app --host 0.0.0.0 --port 8000
```

Interactive docs are at `http://localhost:8000/docs`. The first request takes about a minute while the models load. After that, `/assess` takes a few seconds.

Without a Gemini key everything still works: embeddings run locally, and feedback uses the reviewed templates.

---

## 3. API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | models ready, whether a key is set, thresholds |
| GET | `/units` | | the units |
| GET | `/units/{unit_id}` | | scenario, tasks, skills, requirements, hints and exercises (**no answer keys**) |
| POST | `/assess` | `{unit_id, log, audience: "student"\|"teacher", student_id}` | the report (below). `teacher` adds the expected values and missing links |
| POST | `/feedback` | `{unit_id, log, lang: "en"\|"ar", requirement_ids?, max_items}` | `items[]`, each with `text`, `origin` (`generated_verified` or `template`), `hints`, `exercises`, `sources` (file and page), `guardrail` |
| POST | `/class-summary` | `{unit_id, reports: [ /assess reports ]}` | level counts, heatmap rows per requirement, `next_lesson_focus` (en/ar), `needs_teacher_review` |
| POST | `/retrieve` | `{query, unit_id?, kinds?, k}` | curriculum chunks with page numbers |
| POST | `/verify` | `{text, unit_id}` | each sentence checked against the curriculum |

### Report (from `/assess`)

```jsonc
{
  "practice_level": "U|P|M|D",            // BTEC rule, learning aim only; practice level, not an official grade
  "criteria": {"C.P5": {"status": "VERIFIED", "official_text": "...", "source": {"file": "...", "page": 63}}},
  "requirements": [{
     "id": "R2", "criterion": "C.P5", "skill": "configuring",
     "description": {"en": "...", "ar": "..."},
     "method": "rule|nli|rule+nli",
     "status": "VERIFIED|PARTIAL|CONTRADICTED",
     "evidence": [{"log_id": "L5", "text": "[NET2] ip_addresses = {...}"}],   // always a verbatim log line
     "details": {...}, "hints_used": 0, "needs_teacher_review": false
  }],
  "skills": [{"id": "configuring", "name": {"en","ar"}, "label": "strong|developing|needs_improvement"}],
  "recommended_exercises": [...],
  "integrity": {"quotes_verified": true}
}
```

---

## 4. Action Log format (contract for the simulator team)

Send the whole log on submit. One entry per event:

```jsonc
{"t": "2026-12-06T09:14:22Z", "task": "NET1", "type": "action", "name": "connect"}
{"task": "NET1", "type": "record", "name": "topology", "value": [["Router","Switch"],["Switch","PC1"]]}
{"task": "NET2", "type": "record", "name": "ip_addresses", "value": {"Router":"192.168.1.1","PC1":"192.168.1.21"}}
{"task": "NET2", "type": "record", "name": "gateway", "value": "192.168.1.1"}
{"task": "NET3", "type": "record", "name": "ping_results", "value": {"PC1->Server":"success","PC2->Server":"fail"}}
{"task": "NET4", "type": "claim", "text": "I turned on the firewall because ..."}      // student's own words (Arabic or English)
{"task": "BE",   "type": "hint",  "name": "R3", "value": 1}                             // hint 1 of requirement R3 was opened
```

- `type`: `action` (a click or step), `record` (a value the student entered), `claim` (free text), `hint`.
- `id` is optional. The engine numbers lines `L1, L2, ...` in order, so **keep the log in time order**.
- The action, record and task names must match `data/units/<unit>.json`. If the simulator uses different names, change them in the JSON, not in the code.
- **Network lab (`it_u4`):** the expected topology is in `scenario.expected_links` and must match the simulator's "correct" network. It is currently Router–Switch, Switch–Server, Switch–PC1, Switch–PC2 and Switch–Printer. Unsafe actions are `disable_firewall`, `set_permissions_everyone_full_control` and `keep_default_admin_password`.
- Sample logs are in `data/examples/`: `net_good`, `net_mistakes`, `bus_good`, `bus_mistakes`, `it_excellent`, `it_sloppy` and `it_gaming`.

---

## 5. Deploying on Replit

- Python Repl. Install CPU-only torch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`), otherwise pip downloads the CUDA build (about 2 GB).
- Put `GEMINI_API_KEY` in **Secrets**, never in code.
- Set `EMBED_BACKEND=gemini` in Secrets so the local embedding model is not loaded. That saves about 0.5 GB of RAM. Run `python -c "from skilltwin_rag.retrieve import build_index; build_index('gemini')"` once.
- The NLI model needs about 1.2 GB of RAM. If the Repl runs out of memory, run the engine from a laptop for the demo, with `DEMO_MODE=1` and pre-generated feedback in `data/cache/`.
- Start command: `uvicorn skilltwin_rag.api:app --host 0.0.0.0 --port 8000`. The frontend calls it with `fetch`. CORS is open.

## 6. Honest limits (say these to the judges)

- NLI checks meaning against reference statements the team wrote. It cannot judge every possible good answer. Unclear cases come out PARTIAL or are flagged `needs_teacher_review`, and **the teacher has the final say**.
- Thresholds τe = τc = 0.70 are starting values. They should be calibrated on a labelled set (`scripts/calibrate.py` is still to do).
- The tool reduces the risk of unsupported feedback. It does not guarantee correctness, and it does not produce official BTEC grades.
