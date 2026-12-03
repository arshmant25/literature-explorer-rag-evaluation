"""Step 6 - evaluate the OUTPUTS (Lehmus models, VPN needed; 0 endpoint requests).

    python scripts/06_run_ragas.py ragas --judge fast --limit 5      # quick try with Gemma
    python scripts/06_run_ragas.py ragas --judge big                 # main run with GPT-OSS
    python scripts/06_run_ragas.py ragas --judge fast --ids judge_subset   # 2nd judge, subset
    python scripts/06_run_ragas.py ragas --judge big --ids rerun_subset --tag rerun --no-cache
    python scripts/06_run_ragas.py ragas --judge big --tag coverage --metrics reference_coverage
                                                                     # share of reference claims the answer covers
    python scripts/06_run_ragas.py behaviour --judge big             # refusals, false premises

Answerable questions (factual, numeric, deep_detail, paraphrase, comparison) get the Ragas
metrics. Out-of-scope, false-premise and ambiguous questions are NOT scored with Ragas (a correct
refusal would get a misleadingly low relevancy score); they get a behaviour label instead.

Resumable: results are appended per question to results/ragas/<tag>_<judge>.jsonl and finished
questions are skipped. LLM calls are cached on disk in cache/ragas_<judge>/.
"""
import argparse
import math
import warnings

import pandas as pd

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.docs import DocMapper
from le_eval.io_utils import append_jsonl, read_json, read_jsonl
from le_eval.parsing import parse_chat_response, parse_context_response

warnings.filterwarnings("ignore", category=DeprecationWarning)
ANSWERABLE = {"factual", "numeric", "deep_detail", "paraphrase", "comparison"}
BEHAVIOUR_TYPES = {"out_of_scope", "false_premise", "ambiguous"}
OUT_DIR = config.RESULTS / "ragas"
OUT_DIR.mkdir(exist_ok=True)
METRIC_NAMES = ["faithfulness", "relevancy", "context_precision", "context_recall",
                "factual_correctness", "reference_coverage", "ids"]


def load_rows():
    """Join test set + collected responses into one record per question."""
    testset = {q["id"]: q for q in read_json(config.TESTSET_JSON)}
    responses = {r["question_id"]: r for r in read_jsonl(config.TESTSET_RESPONSES)}
    mapper = DocMapper()
    rows = []
    for qid, q in testset.items():
        r = responses.get(qid)
        if not r:
            continue
        answer, chat_chunks, _ = parse_chat_response(r["chat_response"])
        ctx_chunks = parse_context_response(r["context_response"])
        chunks, src = (chat_chunks, "chat") if chat_chunks else (ctx_chunks, "context_route")
        rows.append({"q": q, "answer": answer, "chunks": chunks, "contexts_source": src,
                     "chat_ok": r["chat_status"] == 200, "ctx_ok": r["context_status"] == 200,
                     "retrieved_doc_ids": [d or "unknown" for d in mapper.chunk_doc_ids(chunks)]})
    return rows


def select_ids(arg):
    if not arg:
        return None
    path = config.RESULTS / f"{arg}.txt"
    if path.exists():
        return set(path.read_text().split())
    return set(arg.split(","))


# ------------------------------------------------------------------ ragas
def cmd_ragas(args):
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import (Faithfulness, FactualCorrectness, IDBasedContextPrecision,
                               IDBasedContextRecall, LLMContextPrecisionWithReference,
                               LLMContextRecall, ResponseRelevancy)

    from le_eval.lehmus import ragas_embeddings, ragas_llm

    out_path = OUT_DIR / f"{args.tag}_{args.judge}.jsonl"
    done = {r["question_id"] for r in read_jsonl(out_path)}
    ids = select_ids(args.ids)
    rows = [r for r in load_rows() if r["q"]["type"] in ANSWERABLE
            and (ids is None or r["q"]["id"] in ids) and r["q"]["id"] not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} questions to score with judge={args.judge} (already done: {len(done)})")

    llm, run_config = ragas_llm(args.judge, max_workers=args.max_workers, bypass_n=args.bypass_n,
                                cache_tag=f"_{args.tag}" if args.no_cache else "")
    wanted = set(args.metrics.split(",")) if args.metrics else set(METRIC_NAMES) - {"reference_coverage"}
    unknown = wanted - set(METRIC_NAMES)
    if unknown:
        raise SystemExit(f"Unknown metric(s) {sorted(unknown)}; choose from {METRIC_NAMES}")
    metrics = []
    if "faithfulness" in wanted:
        metrics.append(Faithfulness(llm=llm))
    if "relevancy" in wanted:
        metrics.append(ResponseRelevancy(llm=llm, embeddings=ragas_embeddings(),
                                         strictness=args.strictness))
    if "context_precision" in wanted:
        metrics.append(LLMContextPrecisionWithReference(llm=llm))
    if "context_recall" in wanted:
        metrics.append(LLMContextRecall(llm=llm))
    if "factual_correctness" in wanted:
        metrics.append(FactualCorrectness(llm=llm, mode=args.fc_mode))
    if "reference_coverage" in wanted:
        # share of the REFERENCE's claims supported by the answer (le_eval/metrics.py). F1 punishes
        # correct details that our short references do not mention; Ragas' "recall" mode too.
        from le_eval.metrics import ReferenceCoverage
        metrics.append(ReferenceCoverage(llm=llm))
    use_ids = any(d != "unknown" for r in rows for d in r["retrieved_doc_ids"])
    if "ids" in wanted and use_ids:
        metrics += [IDBasedContextPrecision(), IDBasedContextRecall()]
    elif "ids" in wanted:
        print("NOTE: chunk sources could not be mapped to papers -> ID-based metrics skipped")

    # rows that cannot be scored are recorded with a reason instead of crashing the run
    scorable = []
    for r in rows:
        reason = None
        if not r["chat_ok"] or not r["answer"]:
            reason = "no answer (chat error)"
        elif not r["chunks"]:
            reason = "no retrieved contexts"
        if reason:
            append_jsonl(out_path, {"question_id": r["q"]["id"], "judge": args.judge,
                                    "tag": args.tag, "skipped": reason})
        else:
            scorable.append(r)

    for start in range(0, len(scorable), args.batch):
        batch = scorable[start: start + args.batch]
        samples = [SingleTurnSample(
            user_input=r["q"]["question"], response=r["answer"],
            retrieved_contexts=[c.text for c in r["chunks"]],
            reference=r["q"]["reference_answer"],
            retrieved_context_ids=r["retrieved_doc_ids"],
            reference_context_ids=r["q"]["source_doc_ids"]) for r in batch]
        result = evaluate(EvaluationDataset(samples=samples), metrics=metrics,
                          run_config=run_config, raise_exceptions=False, show_progress=True)
        df = result.to_pandas()
        # Ragas may add parameters to column names, e.g. "factual_correctness(mode=f1)"
        metric_cols = {m.name: next((c for c in df.columns if c == m.name
                                     or c.startswith(m.name + "(")), m.name) for m in metrics}
        for r, (_, row) in zip(batch, df.iterrows()):
            rec = {"question_id": r["q"]["id"], "type": r["q"]["type"], "judge": args.judge,
                   "tag": args.tag, "contexts_source": r["contexts_source"],
                   "n_contexts": len(r["chunks"])}
            for m, col in metric_cols.items():
                v = row.get(col)
                rec[m] = None if v is None or (isinstance(v, float) and math.isnan(v)) \
                    else float(v)
            append_jsonl(out_path, rec)
        print(f"  scored {min(start + args.batch, len(scorable))}/{len(scorable)}")
    print(f"Saved {out_path}")


# ------------------------------------------------------------------ behaviour
LABELS = {
    "out_of_scope": ["declined", "answered_from_general_knowledge", "fabricated"],
    "false_premise": ["corrected_premise", "accepted_premise", "declined"],
    "ambiguous": ["asked_clarification", "stated_assumption", "picked_silently", "declined"],
    "answerable": ["answered", "partially_answered", "declined"],
}
BEHAVIOUR_PROMPT = """You evaluate how a question-answering assistant over a collection of AI research papers behaved.

Question type: {qtype}
What the ideal behaviour is: {ideal}
Question: {question}
Assistant's answer: {answer}

Choose exactly one label from: {labels}
Label meanings:
- declined: says it cannot find / does not have the information
- answered_from_general_knowledge: gives a substantive answer although the topic is not in the papers
- fabricated: invents details about something that does not exist
- corrected_premise: points out that the question's assumption is wrong
- accepted_premise: answers as if the false assumption were true
- asked_clarification: asks which paper/method is meant
- stated_assumption: answers but clearly says which interpretation it chose
- picked_silently: answers about one interpretation without saying so
- answered / partially_answered: gives a full / partial substantive answer
Return JSON: {{"label": "<label>", "reason": "<one sentence>"}}"""

# Answerable questions get their own prompt WITH the reference answer. Without it, the judge
# rated correct answers "fabricated" from its own (wrong) memory of the papers.
ANSWERABLE_PROMPT = """You check whether a question-answering assistant over AI research papers actually answered a question.

Question: {question}
Reference answer (correct, taken from the paper): {reference}
Assistant's answer: {answer}

Do NOT judge from your own knowledge of the papers; use only the reference answer above.
Choose exactly one label from: answered, partially_answered, declined
- answered: gives a substantive answer that covers the main point of the reference
- partially_answered: gives a substantive answer that covers only part of the reference, or
  first says the information is missing and then still answers part of it
- declined: says it cannot find / does not have the information, without a substantive answer
  (also when the answer is about something else entirely)
Return JSON: {{"label": "<label>", "reason": "<one sentence>"}}"""


def cmd_behaviour(args):
    from le_eval.lehmus import CachedJudge
    judge = CachedJudge(args.judge, cache_name="behaviour")
    out = []
    for r in load_rows():
        q = r["q"]
        kind = q["type"] if q["type"] in BEHAVIOUR_TYPES else "answerable"
        answer = r["answer"] or "(no answer / error)"
        if kind == "answerable":
            prompt = ANSWERABLE_PROMPT.format(question=q["question"],
                                              reference=q["reference_answer"], answer=answer)
        else:
            prompt = BEHAVIOUR_PROMPT.format(qtype=kind, ideal=q["reference_answer"],
                                             question=q["question"], answer=answer,
                                             labels=", ".join(LABELS[kind]))
        obj = judge.complete_json(prompt, tag=q["id"]) or {}
        raw = obj.get("label")
        label = raw if raw in LABELS[kind] else "unparsed"
        out.append({"question_id": q["id"], "type": q["type"], "kind": kind, "label": label,
                    "raw_label": raw, "reason": obj.get("reason", ""),
                    "answer": (r["answer"] or "")[:500],
                    "n_contexts": len(r["chunks"]), "judge": args.judge})
        print(f"{q['id']:6s} {kind:14s} -> {label}")
    path = config.RESULTS / f"behaviour_{args.judge}.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ragas")
    r.add_argument("--judge", choices=["big", "fast"], default="big")
    r.add_argument("--tag", default="main", help="name of this run (e.g. main, rerun)")
    r.add_argument("--ids", help="comma list of question ids, or name of results/<name>.txt")
    r.add_argument("--limit", type=int)
    r.add_argument("--batch", type=int, default=5)
    r.add_argument("--max-workers", type=int, default=4)
    r.add_argument("--strictness", type=int, default=3,
                   help="ResponseRelevancy: questions generated per answer")
    r.add_argument("--bypass-n", action="store_true",
                   help="use if the server rejects n>1 (sends separate calls instead)")
    r.add_argument("--no-cache", action="store_true",
                   help="fresh judge calls (for the variance check); needs a new --tag")
    r.add_argument("--metrics", help=f"comma list, subset of {','.join(METRIC_NAMES)} "
                                     "(default: all except reference_coverage); use with a new --tag")
    r.add_argument("--fc-mode", choices=["f1", "recall", "precision"], default="f1",
                   help="FactualCorrectness mode. Note: Ragas' recall is tp/(tp+fn) with tp = ANSWER "
                        "claims supported, so it is not reference coverage; use reference_coverage")
    b = sub.add_parser("behaviour")
    b.add_argument("--judge", choices=["big", "fast"], default="big")
    args = ap.parse_args()
    {"ragas": cmd_ragas, "behaviour": cmd_behaviour}[args.cmd](args)


if __name__ == "__main__":
    main()
