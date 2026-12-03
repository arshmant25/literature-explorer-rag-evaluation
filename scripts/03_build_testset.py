"""Step 3 - build the test set (0 endpoint requests; Lehmus needed for generate/filter).

    python scripts/03_build_testset.py sample   --n 20            # pick papers (stratified)
    python scripts/03_build_testset.py generate --model fast      # LLM writes candidate questions
    python scripts/03_build_testset.py filter   --model big       # automatic quality checks
    #   -> open data/generated_review.csv, set keep=1/0 where you disagree (optional but advised)
    python scripts/03_build_testset.py merge                      # -> data/testset.json + .csv

Why our own generator instead of Ragas' TestsetGenerator?
* we control the question TYPES (deep detail, numbers, paraphrase) instead of mostly easy ones
* we pick passages from the middle/end of papers, not only the abstract
* every reference answer comes with an evidence quote that we verify is really in the paper
* Ragas' knowledge-graph pipeline needs many embedding calls over long chunks, but the Lehmus
  embedding model only accepts 512 tokens.
Filtering only judges the QUESTION and REFERENCE quality, never the endpoint's answer, so the
test set is not biased toward questions the system finds easy.
"""
import argparse
import random
import re
from collections import Counter

import pandas as pd
from rapidfuzz import fuzz

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.docs import load_inventory
from le_eval.io_utils import read_json, read_jsonl, write_json, write_jsonl

SAMPLE_CSV = config.DATA / "generation_sample.csv"
CANDIDATES = config.DATA / "generated_candidates.jsonl"
REVIEW_CSV = config.DATA / "generated_review.csv"
SEED = 42

GEN_TYPES = {
    "factual": "a specific factual question about a method, finding or definition in the passage",
    "numeric": "a question whose answer is a number, percentage or result reported in the passage",
    "deep_detail": "a question about a specific technical detail (a design choice, step, "
                   "limitation or ablation result) that would NOT be in the paper's abstract",
    "paraphrase": "a question a developer might ask in everyday words, deliberately NOT reusing "
                  "the distinctive terms of the passage (but still answerable only from it)",
}

GEN_PROMPT = """You are helping build a test set for a question-answering system over scientific papers.

Paper title: {title}
Passage (from the {where} of the paper):
\"\"\"{passage}\"\"\"

Write ONE {qtype_desc}.
Rules:
- The question must be answerable from this passage alone and have one clear correct answer.
- The question must be self-contained: mention the method/system name or the paper topic so a reader knows which work is meant (do not say "the passage" or "this paper").
- Do not ask about authors, affiliations, figure/table numbers or references.
- reference_answer: 1-3 sentences, correct and complete according to the passage.
- evidence_quote: copy 1-2 sentences from the passage VERBATIM that support the answer.

Return JSON: {{"question": "...", "reference_answer": "...", "evidence_quote": "..."}}
If the passage has no usable content (e.g. only references or formulas), return {{"skip": true}}."""

CHECK_PROMPT = """You check candidate test questions for a question-answering system over scientific papers.

Paper title: {title}
Source passage:
\"\"\"{passage}\"\"\"

Candidate question: {question}
Candidate reference answer: {reference}

Answer each check with true or false:
1. clear: the question is clear, specific and self-contained (a reader knows which paper/method is meant).
2. answerable: the passage fully supports a single correct answer to the question.
3. reference_correct: the reference answer is correct and complete according to the passage.
4. not_trivial: the question is not answerable from the paper title alone.
Return JSON: {{"clear": bool, "answerable": bool, "reference_correct": bool, "not_trivial": bool, "comment": "short reason"}}"""


# ------------------------------------------------------------------ helpers
def load_text(row) -> str:
    if not isinstance(row.get("text_file"), str):
        return ""
    p = config.TEXT_DIR / row["text_file"]
    return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""


def body_text(text: str) -> str:
    """Cut off the reference list so we never generate questions from it."""
    m = None
    for m in re.finditer(r"\n\s*(references|bibliography)\s*\n", text, flags=re.I):
        pass
    if m and m.start() > len(text) * 0.5:
        return text[:m.start()]
    return text


def pick_passages(text: str, rng: random.Random, size: int = 1400) -> list[tuple[str, str]]:
    """One passage from the early body and one from deep inside the paper."""
    t = re.sub(r"\s+", " ", body_text(text))
    if len(t) < 3 * size:
        return [("body", t[:size])] if len(t) > 400 else []
    out = []
    for where, lo, hi in (("early body", 0.12, 0.40), ("later sections", 0.50, 0.90)):
        start = int(len(t) * rng.uniform(lo, hi))
        dot = t.find(". ", start)
        start = dot + 2 if dot != -1 else start
        out.append((where, t[start:start + size]))
    return out


# ------------------------------------------------------------------ sample
def cmd_sample(args):
    inv = load_inventory()
    if "has_text" not in inv.columns:
        raise SystemExit("Run 02_inventory_documents.py with the papers first.")
    manual = read_json(config.MANUAL_QUESTIONS, [])
    used = {d for q in manual for d in q["source_doc_ids"]}
    pool = inv[(~inv["is_duplicate"]) & (inv["has_text"]) & (~inv["canonical_id"].isin(used))]
    if args.prefer_new:
        # 71% of the collection is 2025+; manual questions mostly cover classics.
        pool = pool[pool["age_group"] != "classic (<=2023)"]
    rng = random.Random(SEED)
    groups = pool.groupby("group")
    share = {g: len(d) / len(pool) for g, d in groups}
    picks = []
    for g, d in groups:                       # proportional allocation, min 2 per group
        k = min(len(d), max(2, round(args.n * share[g])))
        picks += rng.sample(list(d.index), k)
    sample = pool.loc[picks].sort_values(["group", "doc_id"])
    sample[["doc_id", "canonical_id", "Num", "Title", "Category", "group", "age_group",
            "source_type", "text_file", "n_pages"]].to_csv(SAMPLE_CSV, index=False)
    print(sample["group"].value_counts().to_string())
    print(f"\n{len(sample)} papers -> {SAMPLE_CSV}")


# ------------------------------------------------------------------ generate
def cmd_generate(args):
    from le_eval.lehmus import CachedJudge
    judge = CachedJudge(args.model, cache_name="testset_gen")
    sample = pd.read_csv(SAMPLE_CSV)
    inv = load_inventory().set_index("doc_id")
    rng = random.Random(SEED)
    types = list(GEN_TYPES)
    rows, i = [], 0
    for _, s in sample.iterrows():
        text = load_text(inv.loc[s["doc_id"]])
        for where, passage in pick_passages(text, rng):
            qtype = types[i % len(types)]
            if qtype == "numeric" and not re.search(r"\d+(\.\d+)?\s?%|\d+\.\d+", passage):
                qtype = "deep_detail" if where == "later sections" else "factual"
            i += 1
            obj = judge.complete_json(GEN_PROMPT.format(
                title=s["Title"], where=where, passage=passage, qtype_desc=GEN_TYPES[qtype]),
                tag=f"gen|{s['doc_id']}|{where}")
            if not obj or obj.get("skip") or not obj.get("question"):
                continue
            rows.append({"cand_id": f"G{len(rows) + 1:03d}", "type": qtype,
                         "question": obj["question"].strip(),
                         "reference_answer": str(obj.get("reference_answer", "")).strip(),
                         "evidence_quote": str(obj.get("evidence_quote", "")).strip(),
                         "source_doc_ids": [s["canonical_id"]], "source_titles": [s["Title"]],
                         "age_group": s["age_group"], "category_group": s["group"],
                         "passage_where": where, "passage": passage,
                         "generated_by": judge.model})
            print(f"  {rows[-1]['cand_id']} [{qtype}] {rows[-1]['question'][:90]}")
    write_jsonl(CANDIDATES, rows)
    print(f"\n{len(rows)} candidates -> {CANDIDATES}")


# ------------------------------------------------------------------ filter
def cmd_filter(args):
    from le_eval.lehmus import CachedJudge
    judge = CachedJudge(args.model, cache_name="testset_check")
    cands = read_jsonl(CANDIDATES)
    seen, out = [], []
    for c in cands:
        quote_score = fuzz.partial_ratio(c["evidence_quote"].lower(), c["passage"].lower()) \
            if c["evidence_quote"] else 0
        chk = judge.complete_json(CHECK_PROMPT.format(
            title=c["source_titles"][0], passage=c["passage"], question=c["question"],
            reference=c["reference_answer"]), tag=c["cand_id"]) or {}
        dup = max((fuzz.token_set_ratio(c["question"], s) for s in seen), default=0)
        reasons = []
        if quote_score < 90:
            reasons.append("evidence quote not found in passage")
        for k in ("clear", "answerable", "reference_correct", "not_trivial"):
            if chk.get(k) is not True:
                reasons.append(f"check failed: {k}")
        if dup >= 85:
            reasons.append("near-duplicate question")
        seen.append(c["question"])
        out.append({**{k: c[k] for k in ("cand_id", "type", "question", "reference_answer",
                                         "evidence_quote", "age_group", "category_group",
                                         "passage_where")},
                    "source_doc_id": c["source_doc_ids"][0], "source_title": c["source_titles"][0],
                    "quote_match": quote_score, "judge_comment": chk.get("comment", ""),
                    "auto_keep": int(not reasons), "reject_reasons": "; ".join(reasons),
                    "keep": ""})
    df = pd.DataFrame(out)
    df.to_csv(REVIEW_CSV, index=False)
    print(f"{int(df['auto_keep'].sum())}/{len(df)} pass automatic checks -> {REVIEW_CSV}")
    print("Reasons for rejection:", Counter(r for x in df["reject_reasons"] for r in
                                            x.split("; ") if r).most_common())
    print("Now open the CSV: read the questions, put 1 or 0 in 'keep' where you disagree "
          "with auto_keep. Never reject a question because you think the system will fail it.")


# ------------------------------------------------------------------ merge
def cmd_merge(args):
    manual = read_json(config.MANUAL_QUESTIONS, [])
    final = [{**q, "made_by": "manual"} for q in manual]
    stats = {"manual": len(manual), "generated_candidates": 0, "generated_kept": 0}
    if REVIEW_CSV.exists():
        rev = pd.read_csv(REVIEW_CSV, dtype={"keep": "string"})
        cands = {c["cand_id"]: c for c in read_jsonl(CANDIDATES)}
        stats["generated_candidates"] = len(rev)
        keep = rev["keep"].fillna("").str.strip()
        rev["final_keep"] = [int(k) if k in ("0", "1") else int(a)
                             for k, a in zip(keep, rev["auto_keep"])]
        stats["auto_kept"] = int(rev["auto_keep"].sum())
        stats["manual_overrides"] = int((keep.isin(["0", "1"])).sum())
        for r in rev[rev["final_keep"] == 1].itertuples():
            c = cands[r.cand_id]
            final.append({"id": r.cand_id, "type": r.type, "question": r.question,
                          "reference_answer": r.reference_answer,
                          "source_doc_ids": c["source_doc_ids"],
                          "source_titles": c["source_titles"], "source_page": None,
                          "age_group": c["age_group"], "category_group": c["category_group"],
                          "made_by": f"generated ({c['generated_by']})", "verified": True,
                          "evidence_quote": c["evidence_quote"],
                          "notes": f"passage from {c['passage_where']}"})
        stats["generated_kept"] = int(rev["final_keep"].sum())
    write_json(config.TESTSET_JSON, final)
    df = pd.DataFrame(final)
    df.assign(source_doc_ids=df["source_doc_ids"].map("|".join),
              source_titles=df["source_titles"].map(" | ".join)).to_csv(config.TESTSET_CSV,
                                                                        index=False)
    write_json(config.DATA / "testset_stats.json", stats)
    print(pd.crosstab(df["type"], df["age_group"], margins=True).to_string())
    print(f"\n{stats}\nSaved {config.TESTSET_JSON} and {config.TESTSET_CSV}")
    unverified = df[(df["made_by"] == "manual") & (~df["verified"].astype(bool))
                    & df["source_doc_ids"].map(bool)]
    if len(unverified):
        print(f"\nREMINDER: {len(unverified)} manual questions are not yet verified against "
              "the PDFs. Check each reference answer, fill 'source_page', set verified=true "
              "in data/manual_questions.json, then run merge again.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--prefer-new", action=argparse.BooleanOptionalAction, default=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", choices=["fast", "big"], default="fast")
    f = sub.add_parser("filter")
    f.add_argument("--model", choices=["fast", "big"], default="big")
    sub.add_parser("merge")
    args = ap.parse_args()
    {"sample": cmd_sample, "generate": cmd_generate, "filter": cmd_filter,
     "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
