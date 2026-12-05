# Handoff prompt: build the SkillTwin simulator and dashboards

> Paste everything below the line into Claude (Claude Code, claude.ai) or Replit Agent, opened on this repository.

---

You are continuing **SkillTwin AI**, a hackathon project (BTEC hackathon, Jordan). The online submission is due **Monday 7 December 2026 at 8:00 PM**: a working **Replit** project link plus a 2–3 minute video. Scope is fixed. Do not add specializations, 3D, logins or extra features.

## What already exists (do not rewrite it)
`rag/` is the **Skill Readiness Engine**, a Python FastAPI service. Read `rag/README.md` first. It covers:
- the curriculum knowledge base built from the official Pearson specs, with page numbers;
- the rule engine, the NLI verifier and the practice level (U/P/M/D, learning aim only, not an official grade);
- feedback that Gemini writes from retrieved curriculum passages, which a guardrail checks sentence by sentence (a reviewed template is shown if any sentence fails);
- the API: `GET /units/{unit_id}`, `POST /assess`, `POST /feedback`, `POST /class-summary`, `GET /examples`, `GET /demo`;
- **section 4: the Action Log contract.** The simulator must send exactly this format, with names from `rag/data/units/<unit_id>.json`.

Run it: `cd rag && pip install -r requirements.txt && uvicorn skilltwin_rag.api:app --port 8000`, then open `/demo`. Tests: `python tests/run_tests.py` (38 checks).

**Rule: no generative model decides correctness or levels.** The simulator's own state changes are deterministic code. Feedback comes only from `/feedback`.

## What to build
Simulation style: **hybrid**. It's a digital workbench with real-looking tools, a short work shift with a task list, diagnosis, and consequences, where the state changes after every action. Use plain 2D web UI (React or vanilla JS), RTL-ready, Arabic/English toggle, and make it work on mobile.

### 1. IT network lab (main track): `unit_id: "it_u4"`
Scenario: *Set up the office network for Nour Accounting Office*. Devices: Router, Switch, Server, PC1, PC2, Printer.
- **NET1 Connect:** drag cables between devices. On every change, log `{"type":"action","task":"NET1","name":"connect"}`. On "Done", log `{"type":"record","task":"NET1","name":"topology","value":[["Router","Switch"],...]}`.
- **NET2 Configure:** an IP form per device plus the gateway. Log the `configure_ip` action, then the records `ip_addresses` (`{"PC1":"192.168.1.21",...}`) and `gateway`.
- **NET3 Test:** a small terminal with `ipconfig` and `ping <device>`. **Consequences:** ping succeeds only if a cable path exists AND both devices are in 192.168.1.x with unique addresses (deterministic code). Log the `ipconfig` and `ping` actions, then the `ping_results` record (`{"PC1->Server":"success",...}`).
- **NET4 Secure:** toggles and buttons for `enable_firewall`, `set_admin_password`, `create_user_accounts` and `set_folder_permissions`, plus unsafe choices that must be possible: `disable_firewall`, `set_permissions_everyone_full_control` and `keep_default_admin_password`.
- **NET5 Review:** `collect_user_feedback` (a simulated user message), then a text box for improvements.
- After each task, a text box asks "why did you do it this way?". Log the answer as `{"type":"claim","task":"NETx","text":"..."}` (Arabic or English).
- A hint button per requirement shows the hints from `GET /units/it_u4` and logs `{"type":"hint","name":"R1","value":1}`.
- The correct topology is `scenario.expected_links` in `rag/data/units/it_u4.json`. If the simulator's design differs, change that JSON, not the engine.

### 2. Business mini lab: `unit_id: "bus_u3"`
Scenario: *Save Your Business: Café Yasmeen*. The data is in `scenario.data`: opening balance 100 JOD, fixed costs 600 a month, price 5, variable cost 2, sales 150/220/260.
- **CF:** an editable 3-month cash-flow table. Log `closing_balance_m1..m3` and `shortfall_months`.
- **BE:** a break-even calculator with a chart. Log `break_even_units`.
- **RISK:** a shock: a customer pays 200 JOD late, moving it from month 1 to month 2. Log `revised_closing_balance_m1/m2`. Then the student chooses one action from `scenario.decisions`, logged as the `decision` record, and justifies it (a claim). Show the consequence on the cash chart.

### 3. Student view
After submit: `POST /assess` (audience `student`) gives the skills radar and labels, the criteria statuses and the evidence lines. `POST /feedback` with `lang` gives up to 3 feedback cards, each with its source page, hint and suggested exercise. Add a "try again" button that starts a new attempt and shows the improvement between attempts (compare skill labels).

### 4. Teacher view
Keep a list of submitted reports, in memory or in JSON on disk; seed it with `GET /examples` run through `/assess` and label those **DEMO**. `POST /class-summary` gives the heatmap (students × requirements, green/amber/red), the next-lesson focus and the "needs teacher review" flags. Clicking a student opens their evidence, where each requirement shows its log lines and the official Pearson criterion text. Add approve/override with a reason (stored on the frontend side is fine).

## Demo video (2–3 min, per the hackathon brief)
0:00 the problem (not enough lab equipment, the teacher can't see *how* students worked) → 0:30 a student builds the network with mistakes: ping fails, unsafe firewall step, practice level U with exact evidence → a second attempt, D → feedback card with the curriculum page → teacher heatmap and next-lesson focus → 2:00 Business mini lab (proves the engine scales across specializations) → 2:30 next steps.

Say: "practice tool, not an official grade", "every decision cites the student's own log and the Pearson spec", "generated feedback is verified sentence by sentence, otherwise a reviewed template is shown". Do not say "zero hallucination".

## Deployment notes
See `rag/README.md` section 5 for CPU-only torch, Secrets, `EMBED_BACKEND=gemini` and the RAM fallback. Never put the Gemini key in code. Commit messages must not mention AI tools.
