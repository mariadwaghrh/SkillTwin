"""Turn the official Pearson unit specifications into a structured curriculum knowledge base.

Each chunk keeps where it came from (unit, learning aim, content code or criterion,
source file and page) so every later decision can cite it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, field

import pymupdf

from . import config

# Units we ingest: source file, 1-based page range (inclusive) and identity.
UNIT_SOURCES = [
    {
        "unit_id": "it_u4",
        "unit_title": "Unit 4: Introduction to Computer Networking",
        "qualification": "Pearson BTEC International Level 2 in Information Technology (Issue 1)",
        "level": 2,
        "file": "it_l2_spec.pdf",
        "pages": (57, 68),
    },
    {
        "unit_id": "it_u12",
        "unit_title": "Unit 12: IT Technical Support and Management",
        "qualification": "Pearson BTEC International Level 3 in Information Technology (Issue 4)",
        "level": 3,
        "file": "it_l3_spec.pdf",
        "pages": (177, 189),
    },
    {
        "unit_id": "bus_u3",
        "unit_title": "Unit 3: Business Finance",
        "qualification": "Pearson BTEC International Level 3 in Business (Issue 4)",
        "level": 3,
        "file": "business_l3_spec.pdf",
        "pages": (61, 69),
    },
]

_NOISE = [
    re.compile(r"^UNIT \d+:"),
    re.compile(r"^Pearson BTEC International Level"),
    re.compile(r"^Specification – Issue"),
    re.compile(r"^\d{1,3}$"),
]
_TOPIC = re.compile(r"^([A-D]\d) (.+)$")
_AIM_HEADER = re.compile(r"^Learning aims?:? ?([A-D])\b[: ]?(.*)$")
_CRITERION = re.compile(r"^([A-D]{1,2}\.[PMD]\d+)\s+(.*)$")
_LEVEL_PARA = re.compile(r"^For (Distinction|Merit|Pass) standard")


@dataclass
class Chunk:
    id: str
    unit_id: str
    unit_title: str
    qualification: str
    kind: str  # overview | learning_aim | content | criterion | guidance
    text: str
    source: str
    page: int
    learning_aim: str | None = None
    code: str | None = None
    level: str | None = None
    title: str | None = None
    meta: dict = field(default_factory=dict)


def _lines(path, first: int, last: int) -> list[tuple[str, int]]:
    doc = pymupdf.open(path)
    out: list[tuple[str, int]] = []
    for pno in range(first - 1, last):
        for raw in doc[pno].get_text().splitlines():
            line = raw.strip()
            if not line or any(p.match(line) for p in _NOISE):
                continue
            out.append((line, pno + 1))
    return out


def _join(parts: list[str]) -> str:
    text = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not text:
            text = p
        elif text.endswith("-") and not text.endswith(" -"):
            text += p  # re-join a word split across lines, e.g. "break-" + "even"
        else:
            text += " " + p
    text = re.sub(r"\s*•\s*", " • ", text)
    text = re.sub(r"(^|\s)[o–] (?=\S)", r"\1- ", text)  # sub-bullet markers "o" and "–" -> "-"
    text = re.sub(r"\s+", " ", text).strip(" •")
    return text


def _section(lines, start_pat: str, end_pats: list[str]):
    """Return the lines between the first line equal to/starting with start_pat and the first end."""
    start = next((i for i, (l, _) in enumerate(lines) if l.startswith(start_pat)), None)
    if start is None:
        return []
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if any(lines[j][0].startswith(e) for e in end_pats):
            end = j
            break
    return lines[start + 1 : end]


def _bullet_groups(body: list[tuple[str, int]]):
    """Split content lines into top-level bullet groups. Lead-in text before bullets is kept."""
    lead, groups, cur = [], [], None
    for line, page in body:
        if line == "•":
            if cur:
                groups.append(cur)
            cur = {"parts": [], "page": page}
            continue
        if cur is None:
            lead.append(line)
        else:
            cur["parts"].append(line)
    if cur:
        groups.append(cur)
    return _join(lead), groups


def ingest_unit(src: dict) -> list[Chunk]:
    lines = _lines(config.SOURCES / src["file"], *src["pages"])
    base = dict(
        unit_id=src["unit_id"], unit_title=src["unit_title"],
        qualification=src["qualification"], source=src["file"],
    )
    chunks: list[Chunk] = []
    n = 0

    def add(**kw):
        nonlocal n
        n += 1
        chunks.append(Chunk(id=f"{src['unit_id']}-{n:03d}", **base, **kw))

    # Overview: unit in brief + introduction
    brief = _section(lines, "Unit in brief", ["Unit introduction"])
    intro = _section(lines, "Unit introduction", ["Assessment", "Learning aims"])
    if brief:
        add(kind="overview", title="Unit in brief", text=_join([l for l, _ in brief]), page=brief[0][1])
    if intro:
        add(kind="overview", title="Unit introduction", text=_join([l for l, _ in intro]), page=intro[0][1])

    # Learning aims list
    aims: dict[str, str] = {}
    aim_lines = _section(lines, "Learning aims", ["Summary of unit"])
    cur = None
    for line, page in aim_lines:
        if line.startswith("In this unit you will"):
            continue
        m = re.match(r"^([A-D]) (.+)$", line)
        if m:
            cur = m.group(1)
            aims[cur] = m.group(2)
        elif cur:
            aims[cur] += " " + line
    for k, v in aims.items():
        add(kind="learning_aim", learning_aim=k, code=k, title=f"Learning aim {k}",
            text=f"Learning aim {k}: {_join([v])}", page=aim_lines[0][1] if aim_lines else 0)

    # Content: topics and their bullet groups
    content = _section(lines, "Content", ["Assessment criteria"])
    topics: list[dict] = []
    aim = None
    for line, page in content:
        m_aim = re.match(r"^Learning aim ([A-D]):", line)
        m_top = _TOPIC.match(line)
        if m_aim:
            aim = m_aim.group(1)
            continue
        if m_top:
            topics.append({"code": m_top.group(1), "title": m_top.group(2), "aim": aim or m_top.group(1)[0],
                           "page": page, "body": []})
            continue
        if topics:
            topics[-1]["body"].append((line, page))
    for t in topics:
        lead, groups = _bullet_groups(t["body"])
        head = f"{t['code']} {t['title']}."
        if lead:
            head += f" {lead}"
        if not groups:
            add(kind="content", learning_aim=t["aim"], code=t["code"], title=t["title"],
                text=head, page=t["page"])
        for g in groups:
            add(kind="content", learning_aim=t["aim"], code=t["code"], title=t["title"],
                text=f"{head} {_join(g['parts'])}", page=g["page"])

    # Assessment criteria
    crit_lines = _section(lines, "Assessment criteria", ["Further information for teachers"])
    crits: list[dict] = []
    for line, page in crit_lines:
        m = _CRITERION.match(line)
        if m:
            crits.append({"code": m.group(1), "parts": [m.group(2)], "page": page})
            continue
        if line.startswith(("Learning aim", "Pass", "Merit", "Distinction", "Essential information",
                            "This unit is assessed", "used to assess", "The recommended structure",
                            "suitable forms", "assignments and", "There is a maximum", "The relationship")):
            if crits:
                crits[-1]["closed"] = True
            continue
        if crits and not crits[-1].get("closed"):
            crits[-1]["parts"].append(line)
    level_name = {"P": "Pass", "M": "Merit", "D": "Distinction"}
    for c in crits:
        lvl = level_name[c["code"].split(".")[1][0]]
        text = _join(c["parts"])
        text = text.replace("organisatio.", "organisation.")  # typo in the source PDF
        add(kind="criterion", learning_aim=c["code"].split(".")[0], code=c["code"], level=lvl,
            title=f"{c['code']} ({lvl})", text=f"{c['code']} ({lvl}): {text}", page=c["page"])

    # Essential information for assessment decisions, per aim and level
    guide = _section(lines, "Essential information for assessment decisions",
                     ["Links to other units", "Assessment controls", "Opportunities to develop"])
    aim, aims_label, level, buf, page0 = None, None, None, [], 0

    def flush():
        if aim and not level and buf:  # guidance that applies to all levels of the aim
            add(kind="guidance", learning_aim=aim, level="All",
                title=f"Assessment decisions: {aims_label}, all levels",
                text=f"{aims_label}, all levels: {_join(buf)}", page=page0,
                meta={"learning_aims": [aim]})
        if aim and level and buf:
            add(kind="guidance", learning_aim=aim, level=level,
                title=f"Assessment decisions: {aims_label}, {level}",
                text=f"{aims_label}, {level} standard: {_join(buf)}", page=page0,
                meta={"learning_aims": aims_label.split()[-1:] if " and " not in aims_label
                      else [aims_label.split()[-3], aims_label.split()[-1]]})

    for line, page in guide:
        # "Learning aim B" or a shared block such as "Learning aims B and C"
        m_aim = re.match(r"^Learning aims? ([A-D])(?: and ([A-D]))?\s*$", line)
        m_lvl = _LEVEL_PARA.match(line)
        if m_aim:
            flush()
            aim, level, buf, page0 = m_aim.group(1), None, [], page
            aims_label = line.strip()
            continue
        if m_lvl:
            flush()
            level, buf, page0 = m_lvl.group(1), [line], page
            continue
        if aim:
            buf.append(line)
    flush()
    return chunks


def build_kb() -> list[Chunk]:
    config.KB_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks: list[Chunk] = []
    for src in UNIT_SOURCES:
        all_chunks.extend(ingest_unit(src))
    with open(config.KB_DIR / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return all_chunks


def load_chunks() -> list[dict]:
    path = config.KB_DIR / "chunks.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    cs = build_kb()
    from collections import Counter
    print(len(cs), Counter((c.unit_id, c.kind) for c in cs))
