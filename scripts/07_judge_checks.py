"""Step 7 - can we trust the LLM judge? (no endpoint requests)

    python scripts/07_judge_checks.py make-subsets            # writes results/judge_subset.txt (20)
                                                              #    and results/rerun_subset.txt (10)
    python scripts/07_judge_checks.py export-manual           # results/manual_labels.csv to fill in
    #   -> fill my_* columns yourself (0, 0.5 or 1), save the CSV
    python scripts/07_judge_checks.py report                  # agreement tables -> results/judge_checks.md

Needs: ragas results for --judge big (main), and for the subsets
       06_run_ragas.py ragas --judge fast --ids judge_subset
       06_run_ragas.py ragas --judge big --ids rerun_subset --tag rerun --no-cache
"""
import argparse
import random

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.io_utils import read_json, read_jsonl
from le_eval.parsing import parse_chat_response, parse_context_response

RAGAS_DIR = config.RESULTS / "ragas"
MANUAL = config.RESULTS / "manual_labels.csv"
# your label column -> the Ragas column it is compared with
MANUAL_TO_METRIC = [("my_faithful", "faithfulness"), ("my_correct", "factual_correctness"),
                    ("my_correct", "reference_coverage"),
                    ("my_context_has_answer", "context_recall")]
SEED = 11


def load_scores(tag: str, judge: str) -> pd.DataFrame:
    rows = [r for r in read_jsonl(RAGAS_DIR / f"{tag}_{judge}.jsonl") if "skipped" not in r]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.columns = [c.split("(")[0] for c in df.columns]   # factual_correctness(mode=f1) -> ...
    df = df.drop_duplicates("question_id", keep="last").set_index("question_id")
    num = [c for c in df.columns if c not in ("type", "judge", "tag", "contexts_source")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return df


def cmd_make_subsets(args):
    testset = [q for q in read_json(config.TESTSET_JSON)
               if q["type"] in {"factual", "numeric", "deep_detail", "paraphrase", "comparison"}]
    rng = random.Random(SEED)
    rng.shuffle(testset)
    by_type = {}
    for q in testset:
        by_type.setdefault(q["type"], []).append(q["id"])
    picks = []
    while len(picks) < 20 and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(picks) < 20:
                picks.append(by_type[t].pop())
    (config.RESULTS / "judge_subset.txt").write_text("\n".join(picks))
    (config.RESULTS / "rerun_subset.txt").write_text("\n".join(picks[:10]))
    print(f"judge_subset: {len(picks)} ids, rerun_subset: 10 ids (saved in results/)")


def cmd_export_manual(args):
    ids = (config.RESULTS / "judge_subset.txt").read_text().split()
    testset = {q["id"]: q for q in read_json(config.TESTSET_JSON)}
    resp = {r["question_id"]: r for r in read_jsonl(config.TESTSET_RESPONSES)}
    rows = []
    for qid in ids:
        q, r = testset[qid], resp.get(qid, {})
        answer, chat_chunks, _ = parse_chat_response(r.get("chat_response"))
        chunks = chat_chunks or parse_context_response(r.get("context_response"))
        rows.append({"question_id": qid, "type": q["type"], "question": q["question"],
                     "reference_answer": q["reference_answer"], "system_answer": answer,
                     "retrieved_contexts": "\n---\n".join(c.text[:700] for c in chunks),
                     "my_faithful": "", "my_correct": "", "my_context_has_answer": "",
                     "my_notes": ""})
    pd.DataFrame(rows).to_csv(MANUAL, index=False)
    print(f"Saved {MANUAL}. Fill in, per row (0 = no, 0.5 = partly, 1 = yes):\n"
          "  my_faithful           - is every claim in the answer supported by the contexts?\n"
          "  my_correct            - is the answer correct compared with the reference?\n"
          "  my_context_has_answer - do the contexts contain the information of the reference?")


def agreement(a: pd.Series, b: pd.Series) -> dict:
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 3:
        return {"n": len(both)}
    x, y = both.iloc[:, 0].astype(float), both.iloc[:, 1].astype(float)
    rho = spearmanr(x, y).statistic
    return {"n": len(both), "spearman": round(float(rho), 3) if not np.isnan(rho) else None,
            "mean_abs_diff": round(float((x - y).abs().mean()), 3),
            "agree_at_0.5": round(float(((x >= 0.5) == (y >= 0.5)).mean()), 3)}


def cmd_report(args):
    lines = ["# Judge checks\n"]
    main = load_scores("main", "big")
    if main.empty:
        raise SystemExit("No results/ragas/main_big.jsonl yet.")
    cov = load_scores("coverage", "big")             # optional: Reference Coverage (06 --tag coverage)
    if not cov.empty and "reference_coverage" in cov.columns:
        main["reference_coverage"] = cov["reference_coverage"]
    metrics = [c for c in main.columns if c not in ("type", "judge", "tag", "contexts_source",
                                                    "n_contexts")]
    # 1. failed scores (NaN) per metric
    lines += ["## 1. Missing scores (judge output could not be parsed)\n",
              pd.DataFrame({"n_scored": main[metrics].notna().sum(),
                            "n_missing": main[metrics].isna().sum()}).to_markdown(), ""]
    # 2. you vs judge
    if MANUAL.exists():
        man = pd.read_csv(MANUAL).set_index("question_id")
        res = {}
        for mcol, rcol in MANUAL_TO_METRIC:
            if rcol in main.columns and man[mcol].notna().any():
                res[f"{mcol} vs {rcol}"] = agreement(man[mcol], main[rcol])
        lines += ["## 2. Your labels vs GPT-OSS judge\n",
                  pd.DataFrame(res).T.to_markdown() if res else "(manual labels not filled yet)", ""]
    # 3. judge vs judge
    fast = load_scores("main", "fast")
    if not fast.empty:
        res = {m: agreement(main[m], fast[m]) for m in metrics if m in fast.columns}
        lines += ["## 3. GPT-OSS (big) vs Gemma (fast) on the same questions\n",
                  pd.DataFrame(res).T.to_markdown(), ""]
    # 4. rerun variance
    rerun = load_scores("rerun", "big")
    if not rerun.empty:
        res = {m: agreement(main[m], rerun[m]) for m in metrics if m in rerun.columns}
        lines += ["## 4. Same judge, fresh rerun (variance)\n", pd.DataFrame(res).T.to_markdown(),
                  ""]
    out = config.RESULTS / "judge_checks.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-subsets")
    sub.add_parser("export-manual")
    sub.add_parser("report")
    args = ap.parse_args()
    {"make-subsets": cmd_make_subsets, "export-manual": cmd_export_manual,
     "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
