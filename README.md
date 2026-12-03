# LiteratureExplorer RAG evaluation

Black-box evaluation of XYZ Inc.'s **LiteratureExplorer** RAG endpoint (Titan Text Embeddings v2
+ Amazon Nova Lite v1:0) for the AI Engineering course. It has two parts:

1. **Output quality** with [Ragas](https://docs.ragas.io) (LLM-as-a-judge on Lehmus AI models).
2. **System tests**: latency, error handling, consistency, robustness, collection coverage and
   prompt injection.

Everything the endpoint returned is saved in `raw_responses/`, so all results can be checked and
re-analysed **without calling the endpoint again**.

## 0. Where to find each deliverable (for assessors)

The report (DOCX/PDF, 3 pages + appendix) is submitted separately; this repository holds
everything else.

| Deliverable | Location |
|---|---|
| **Code** | `scripts/01_*.py` … `scripts/08_analyze.py` (run in order) and the shared package `src/le_eval/` |
| **README** (how to run, command-line options) | this file, sections 1–3 |
| **Test set** (final, filtered set actually used, 106 questions) | [`data/testset.json`](data/testset.json) and the same content as [`data/testset.csv`](data/testset.csv). Fields: question type, reference answer, source document id/title/page (section 5) |
| **Raw responses** | [`raw_responses/testset_responses.jsonl`](raw_responses/testset_responses.jsonl): one line per test question with the full `/v1/context` and `/v1/chat/completions` responses, status codes and latencies. [`raw_responses/endpoint_calls.jsonl`](raw_responses/endpoint_calls.jsonl): **every** request sent to the endpoint (477), including all system tests |
| **Results behind the report** | [`results/summary.md`](results/summary.md) (all tables), [`results/examples.md`](results/examples.md) (concrete failure examples), [`results/judge_checks.md`](results/judge_checks.md) (judge reliability), `results/ragas/*.jsonl` (per-question Ragas scores), `results/system_*` (system tests) |

| Assessment criterion | Where it is addressed |
|---|---|
| **Choice of Ragas metrics, correctly applied** | `scripts/06_run_ragas.py` (Faithfulness, Response Relevancy, Context Precision/Recall with reference, Factual Correctness, ID-based context precision/recall); custom **Reference Coverage** in `src/le_eval/metrics.py`; judge wiring in `src/le_eval/lehmus.py`. Why each metric was chosen: report section 1 |
| **Critical interpretation (what the numbers can and cannot show)** | `results/judge_checks.md` (own labels vs judge, second judge, re-run stability), section 6 below ("Known limitations"), report section 2 "Limits" |
| **Test set not biased toward easy questions** | `scripts/03_build_testset.py` + `data/manual_questions.json`: 8 question types incl. deep-detail, paraphrase, comparison, false-premise, ambiguous and out-of-scope; papers sampled across age groups (classic / 2024 / 2025+) and categories (`data/generation_sample.csv`); generated questions filtered by an LLM and by hand (`data/generated_review.csv`); manual references checked against the PDFs (`scripts/03b_verify_manual.py`, `data/manual_verification.csv`). Composition tables: top of `results/summary.md` |
| **Meaningful system tests beyond Ragas** | `scripts/05_system_tests.py` → `results/system_errors.csv` (error handling, malformed input, long input), `system_consistency.jsonl` (repeat stability), `system_robustness.jsonl` (typos/rephrasing), `system_coverage.csv` (which papers can be retrieved at all), `system_injection.csv` (prompt injection); latency + cold start in `results/summary.md` and `results/fig_latency.png`; API format check in `results/api_inspection.md`; document-collection checks (duplicates, unreadable PDFs) in `results/inventory_summary.md` |
| **Reproducibility** | Sections 1–3 below; `pytest -q` runs without any API access; `python scripts/08_analyze.py` and `python scripts/07_judge_checks.py report` rebuild every table from the committed files, offline |

---

## 1. Setup (once)

Requires Python 3.11 or newer (tested with 3.13).

```bash
git clone <this repo> && cd literature-explorer-rag-evaluation
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
```

Fill in `.env` (endpoint URL + key, Lehmus URL + key; both URLs and keys are in the assignment
brief and must stay private). **Never commit `.env`** (it is in `.gitignore`).

Check that the code works without spending any requests:

```bash
pytest -q                      # unit tests, use a local mock server
```

## 2. Which steps need what

| Step | Script | Endpoint requests | Needs VPN (Lehmus) | Output |
|---|---|---|---|---|
| 1 | `01_inspect_api.py` | 4 | no | `results/api_inspection.md` |
| 2 | `02_inventory_documents.py` | 0 | no | `data/doc_inventory.csv`, `results/inventory_summary.md` |
| 3 | `03_build_testset.py` | 0 | yes (generate, filter) | `data/testset.json`, `data/testset.csv` |
| 3b | `03b_verify_manual.py` | 0 | yes | `data/manual_verification.csv` (checks manual references against the PDFs) |
| 4 | `04_collect_responses.py` | ~2 per question | no | `raw_responses/testset_responses.jsonl` |
| 5 | `05_system_tests.py` | ~270 in total | no | `results/system_*.csv/jsonl` |
| 6 | `06_run_ragas.py` | 0 | yes | `results/ragas/*.jsonl`, `results/behaviour_big.csv` |
| 7 | `07_judge_checks.py` | 0 | no (uses step 6 output) | `results/judge_checks.md` |
| 8 | `08_analyze.py` | 0 | no | `results/summary.md`, `results/examples.md`, figures |

Every endpoint call goes through `src/le_eval/endpoint_client.py`, which:
- sends at most **2 requests in parallel**,
- waits 5 s, 15 s and then 30 s before retrying a 429/502/503/504 (never a tight loop),
- **caches** every response in `raw_responses/endpoint_calls.jsonl` (the same request is never sent twice),
- counts requests in `raw_responses/request_counter.json` and **stops at 950**.

## 3. Run order (full evaluation)

```bash
# Step 1: see the real response format (check that chunks have text + source)
python scripts/01_inspect_api.py

# Step 2: document collection (download papers.zip first, ~1 GB)
python scripts/02_inventory_documents.py --zip path/to/papers.zip

# Step 3: test set  (VPN on)
python scripts/03_build_testset.py sample --n 20
python scripts/03_build_testset.py generate --model fast
python scripts/03_build_testset.py filter --model big
#   -> review data/generated_review.csv (keep column), verify manual reference answers
python scripts/03b_verify_manual.py           # checks each manual reference against its PDF pages
#   -> read data/manual_verification.csv, then set verified/source_page in data/manual_questions.json
python scripts/03_build_testset.py merge

# Step 4: collect answers (try --limit 3 first)
python scripts/04_collect_responses.py

# Step 5: system tests
python scripts/05_system_tests.py all
python scripts/05_system_tests.py cold      # 3 times, each after >= 20 min of no requests

# Step 6: Ragas + behaviour  (VPN on)
python scripts/06_run_ragas.py ragas --judge fast --limit 3       # smoke test
python scripts/06_run_ragas.py ragas --judge big                  # main run
python scripts/06_run_ragas.py ragas --judge big --tag coverage --metrics reference_coverage
python scripts/06_run_ragas.py behaviour --judge big

# Step 7: trust the judge?
python scripts/07_judge_checks.py make-subsets
python scripts/07_judge_checks.py export-manual                   # then fill the CSV yourself
python scripts/06_run_ragas.py ragas --judge fast --ids judge_subset
python scripts/06_run_ragas.py ragas --judge big --ids rerun_subset --tag rerun --no-cache
python scripts/07_judge_checks.py report

# Step 8: tables, figures, examples for the report
python scripts/08_analyze.py
```

All scripts can be re-run safely: endpoint responses and judge outputs are cached, and Ragas
skips questions that are already scored.

### Re-analysing without any API access
Everything needed is in git: `data/testset.json`, `raw_responses/`, `results/`. Run
`python scripts/08_analyze.py` (and `07_judge_checks.py report`): no network needed.

### Useful options
- `04_collect_responses.py --limit N`: only the first N questions
- `05_system_tests.py consistency --n 15 --repeats 3`, `coverage --n 50`
- `06_run_ragas.py ragas --judge big|fast --tag NAME --ids a,b,c|subset_name --limit N
  --batch 5 --max-workers 4 --strictness 3 --bypass-n --no-cache --metrics a,b --fc-mode f1`
  (`--bypass-n` if the Lehmus server rejects `n>1`; `--strictness 1` makes Answer Relevancy cheaper;
  `--metrics` picks a subset of `faithfulness,relevancy,context_precision,context_recall,
  factual_correctness,reference_coverage,ids`)

### Dry run without spending real requests
```bash
python tests/mock_server.py --port 8765 --mode endpoint     # terminal 1
python tests/mock_server.py --port 8766 --mode lehmus       # terminal 2
# in a COPY of the repo, set ENDPOINT_BASE_URL=http://127.0.0.1:8765, ENDPOINT_API_KEY=test-key,
# LEHMUS_BASE_URL=http://127.0.0.1:8766/v1 and run the scripts.
```

## 4. Repository layout

```
src/le_eval/        config, endpoint client (cache/retry/budget), response parsing,
                    document mapping, Lehmus judge wiring
scripts/            01-08, run in order
data/               documents.csv (given), manual_questions.json, robustness_variants.json,
                    testset.json / testset.csv (FINAL test set), doc_inventory.csv
raw_responses/      endpoint_calls.jsonl (every call), testset_responses.jsonl, request counter
results/            all metric results, system tests, summary.md, examples.md, figures
cache/              judge/generation caches (JSONL); Ragas disk cache is git-ignored
tests/              unit tests + mock server
```

Not in the repository (git-ignored): `.env` (secrets), the paper collection `papers.zip` and
`data/papers/`, `data/extracted_text/` (1 GB, re-created by script 02 from `papers.zip`) and the
report itself (submitted separately). Only scripts 02, 03 and 03b need the papers; the analysis
(07, 08) runs from the committed files.

Results files in detail:

```
results/ragas/main_big.jsonl      Ragas scores, judge GPT-OSS 120B, all answerable questions
results/ragas/coverage_big.jsonl  Reference Coverage (custom metric), GPT-OSS 120B
results/ragas/main_fast.jsonl     same metrics with the second judge (Gemma 4) on a subset
results/ragas/rerun_big.jsonl     re-run of GPT-OSS 120B without cache (judge stability)
results/behaviour_big.csv         answered / declined / corrected-premise labels per question
results/manual_labels.csv         my own labels for 20 answers (checks the judge)
```

## 5. Test set fields

`id, type, question, reference_answer, source_doc_ids, source_titles, source_page, age_group,
category_group, made_by (manual / generated (model)), verified, evidence_quote (generated only),
notes`. Types: `factual, numeric, deep_detail, paraphrase, comparison, false_premise, ambiguous,
out_of_scope`. Doc ids `D001`-`D183` follow the row order of `documents.csv` (the list's own
`Num` column has a duplicate, 92).

## 6. Known limitations of this tooling
- **Factual Correctness (F1) underestimates correctness with short references.** Ragas splits the
  answer into claims and checks them against the reference; a correct answer that names the model
  or dataset ("the big Transformer reached 28.4 BLEU on WMT 2014 En-De") has no claim "supported"
  by a terse reference ("28.4 BLEU ..."), so it scores 0. Ragas' `recall` mode does not help
  (its tp still counts answer claims). We therefore add **Reference Coverage**
  (`src/le_eval/metrics.py`): the share of the reference's claims that the answer supports, using
  the same Ragas prompts. It measures completeness against the reference, so it still deducts
  for secondary details in the reference that the answer omits.
- **Behaviour labels for answerable questions** are judged with the reference answer in the prompt.
  Without it, the judge labelled verified-correct answers "fabricated" from its own memory.
- Chunk sources look like `"175 - WOLF.pdf"`: the number is the row in `documents.csv`
  (= doc_id D175), not the list's `Num` column (they differ after the duplicate 92).
- Manual reference answers were drafted from the papers' well-known content and then checked
  against the PDFs with `03b_verify_manual.py` (GPT-OSS 120B reads the paper pages; every evidence
  quote is located in the PDF text, weak matches were read by hand). The check is LLM-assisted, so
  a subtle error in a reference answer can still have been missed.
