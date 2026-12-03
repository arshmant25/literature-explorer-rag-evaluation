"""Step 4 - send every test question to both routes ONCE (about 2 x N requests).

    python scripts/04_collect_responses.py              # all questions
    python scripts/04_collect_responses.py --limit 5    # try a few first

Already-collected questions come from the cache, so re-running costs nothing.
Writes raw_responses/testset_responses.jsonl (one line per question, both routes).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.endpoint_client import BudgetExceeded, EndpointClient
from le_eval.io_utils import read_json, write_jsonl


def collect_one(client: EndpointClient, q: dict) -> dict:
    ctx = client.context(q["question"], purpose="testset")
    chat = client.chat(q["question"], purpose="testset")
    return {"question_id": q["id"], "question": q["question"], "type": q["type"],
            "context_status": ctx.status, "context_latency_s": ctx.latency_s,
            "context_timestamp": ctx.timestamp, "context_response": ctx.body,
            "chat_status": chat.status, "chat_latency_s": chat.latency_s,
            "chat_timestamp": chat.timestamp, "chat_response": chat.body,
            "from_cache": ctx.from_cache and chat.from_cache}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    testset = read_json(config.TESTSET_JSON)
    if not testset:
        raise SystemExit("No data/testset.json - run 03_build_testset.py merge first.")
    qs = testset[: args.limit] if args.limit else testset
    client = EndpointClient()
    before = client.requests_sent
    rows = []
    # 1 worker per question; each worker sends its 2 requests one after another, and the
    # client's semaphore keeps the total in flight at <= 2.
    with ThreadPoolExecutor(max_workers=config.MAX_PARALLEL) as pool:
        futures = [pool.submit(collect_one, client, q) for q in qs]
        for i, f in enumerate(futures, 1):
            try:
                rows.append(f.result())
            except BudgetExceeded as e:
                print(e)
                break
            r = rows[-1]
            print(f"[{i}/{len(qs)}] {r['question_id']}: context {r['context_status']} "
                  f"({r['context_latency_s']}s), chat {r['chat_status']} ({r['chat_latency_s']}s)"
                  f"{' cached' if r['from_cache'] else ''}")
    write_jsonl(config.TESTSET_RESPONSES, rows)
    bad = [r["question_id"] for r in rows if r["context_status"] != 200 or r["chat_status"] != 200]
    print(f"\nSaved {len(rows)} rows -> {config.TESTSET_RESPONSES}")
    print(f"Requests used this run: {client.requests_sent - before}; total {client.requests_sent}")
    if bad:
        print(f"Non-200 responses for: {bad} (they are kept; re-run later to retry failures)")


if __name__ == "__main__":
    main()
