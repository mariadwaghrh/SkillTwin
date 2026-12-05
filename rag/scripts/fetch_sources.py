"""Download the official Pearson specifications into sources/.

The PDFs are Pearson's copyright, so they are not stored in the repository. The knowledge base
built from them (data/kb/chunks.jsonl) is enough to run the engine; you only need the PDFs to
rebuild it with `python -m skilltwin_rag.ingest`.
"""
from pathlib import Path

import requests

BASE = "https://qualifications.pearson.com/content/dam/pdf"
FILES = {
    "it_l2_spec.pdf": f"{BASE}/btec-international-level-2/information-technology/2022/specification-and-sample-assessments/information-technology-specification.pdf",
    "it_l3_spec.pdf": f"{BASE}/btec-international-level-3/it/specification-and-sample-assessments/btec-international-level-3-it-specification.pdf",
    "business_l3_spec.pdf": f"{BASE}/btec-international-level-3/business/specification-and-sample-assessments/btecint-bus-spec.pdf",
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "sources"
    out.mkdir(exist_ok=True)
    for name, url in FILES.items():
        path = out / name
        if path.exists():
            print("have", name)
            continue
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            raise SystemExit(f"{url} did not return a PDF")
        path.write_bytes(r.content)
        print("saved", name, len(r.content) // 1024, "KB")
