"""Step 3b - help verify the hand-written reference answers against the PDFs (0 endpoint requests).

    python scripts/03b_verify_manual.py            # VPN on; writes data/manual_verification.csv

For every manual question with a source paper, the pages of that paper are ranked by term
overlap with the question + reference answer, and GPT-OSS 120B reads the best pages and says
whether the reference answer is supported, on which page, with a verbatim quote.
The script does NOT change data/manual_questions.json: a human reads the CSV, checks the quotes
and then applies fixes / sets verified=true. Quotes are checked automatically against the page text.
"""
import argparse
import math
import re
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.docs import load_inventory
from le_eval.io_utils import read_json

OUT_CSV = config.DATA / "manual_verification.csv"
STOP = set("the a an of and or to in on for with by is are was were be as at that this which what "
           "how why does do did from it its their they than into use used using paper".split())

PROMPT = """You verify a reference answer for a test question against the source paper.

Paper: {title}
Pages from the paper (page numbers in brackets). Use ONLY these pages, not your own knowledge:
{pages}

Question type: {qtype}
Question: {question}
Reference answer: {reference}

Note: for a "false_premise" question, the reference answer should point out that the question's
premise is wrong; check that the paper supports that correction.

Decide:
- verdict: "correct" (every claim in the reference is supported by these pages),
  "partly" (main point supported, but some detail is wrong, missing or not in these pages),
  "wrong" (contradicted by the pages), or "not_found" (these pages do not contain the information).
- page: the page number with the main evidence (integer, or null).
- evidence_quote: 1-2 sentences copied VERBATIM from the pages.
- problem: what is wrong or unsupported (empty if correct).
- corrected_reference: a corrected reference answer if verdict is partly/wrong, else "".
Return JSON: {{"verdict": "...", "page": 1, "evidence_quote": "...", "problem": "...", "corrected_reference": "..."}}"""


def pdf_pages(row) -> list[str]:
    """Text per page, read directly from the PDF (02 joins pages, so page numbers are lost there)."""
    path = config.DATA / "papers" / str(row["matched_file"])
    if path.suffix.lower() == ".pdf" and path.exists():
        from pypdf import PdfReader
        out = []
        for pg in PdfReader(str(path)).pages:
            try:
                out.append(pg.extract_text() or "")
            except Exception:
                out.append("")
        return out
    txt = config.TEXT_DIR / str(row["text_file"])           # non-PDF source: one "page"
    return [txt.read_text(encoding="utf-8", errors="ignore")] if txt.exists() else []


def tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", s.lower()) if t not in STOP]


def top_pages(pages: list[str], query: str, k: int, max_chars: int) -> list[int]:
    """Rank pages by IDF-weighted term overlap with the query (a tiny BM25-like score)."""
    docs = [Counter(tokens(p)) for p in pages]
    n = len(docs)
    df = Counter(t for d in docs for t in d)
    q = set(tokens(query))
    scores = []
    for i, d in enumerate(docs):
        s = sum(math.log(1 + n / df[t]) * (1 + math.log(d[t])) for t in q if d.get(t))
        scores.append((s, i))
    picked, used = [], 0
    for s, i in sorted(scores, reverse=True):
        if len(picked) >= k or used + len(pages[i]) > max_chars:
            continue
        picked.append(i)
        used += len(pages[i])
    return sorted(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fast", "big"], default="big")
    ap.add_argument("--pages", type=int, default=4, help="pages per source paper")
    ap.add_argument("--ids", default="", help="comma-separated question ids (default: all)")
    args = ap.parse_args()

    from le_eval.lehmus import CachedJudge
    judge = CachedJudge(args.model, cache_name="manual_verify")
    inv = load_inventory().set_index("doc_id")
    questions = [q for q in read_json(config.MANUAL_QUESTIONS, []) if q["source_doc_ids"]]
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    rows = []
    for q in questions:
        blocks, page_text = [], {}
        per_doc_chars = 24000 // len(q["source_doc_ids"])
        for did in q["source_doc_ids"]:
            pages = pdf_pages(inv.loc[did])
            for i in top_pages(pages, q["question"] + " " + q["reference_answer"],
                               args.pages, per_doc_chars):
                page_text[(did, i + 1)] = pages[i]
                blocks.append(f"[{did} page {i + 1}]\n{pages[i].strip()}")
        if not blocks:                    # never let the judge answer from memory
            print(f"{q['id']:5s} no pages found - check by hand")
            rows.append({"id": q["id"], "type": q["type"], "docs": "|".join(q["source_doc_ids"]),
                         "question": q["question"], "reference_answer": q["reference_answer"],
                         "verdict": "no_pages"})
            continue
        res = judge.complete_json(PROMPT.format(
            title=" | ".join(q["source_titles"]), pages="\n\n".join(blocks), qtype=q["type"],
            question=q["question"], reference=q["reference_answer"]), tag=q["id"]) or {}
        quote = res.get("evidence_quote") or ""
        quote_match = max((fuzz.partial_ratio(quote.lower(), t.lower()) for t in page_text.values()),
                          default=0) if quote else 0
        rows.append({"id": q["id"], "type": q["type"], "docs": "|".join(q["source_doc_ids"]),
                     "pages_shown": " ".join(f"{d}:{p}" for d, p in page_text),
                     "question": q["question"], "reference_answer": q["reference_answer"],
                     "verdict": res.get("verdict", "ERROR"), "page": res.get("page"),
                     "quote_match": round(quote_match), "evidence_quote": quote,
                     "problem": res.get("problem", ""),
                     "corrected_reference": res.get("corrected_reference", "")})
        print(f"{q['id']:5s} {rows[-1]['verdict']:9s} page={rows[-1]['page']} quote={round(quote_match)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("\n", df["verdict"].value_counts().to_string(), f"\n-> {OUT_CSV}")
    print("Read every row that is not 'correct' (and quote_match < 90) before changing "
          "data/manual_questions.json.")


if __name__ == "__main__":
    main()
