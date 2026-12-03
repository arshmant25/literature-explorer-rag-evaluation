"""Step 1 - look at what the endpoint actually returns (4 requests).

    python scripts/01_inspect_api.py

Writes results/api_inspection.md. Read it, and if the parsed chunks look wrong
(no text or no source), adjust the key lists at the top of src/le_eval/parsing.py.
"""
import json

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.endpoint_client import EndpointClient
from le_eval.parsing import parse_chat_response, parse_context_response

QUESTIONS = ["What is WOLF?",
             "Which benchmarks were used to evaluate ReAct?"]


def key_tree(obj, indent=0, max_items=2):
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lines.append(f"{pad}- {k}: {type(v).__name__}")
            lines += key_tree(v, indent + 1)
    elif isinstance(obj, list):
        lines.append(f"{pad}(list of {len(obj)})")
        for v in obj[:max_items]:
            lines += key_tree(v, indent + 1)
    return lines


def main():
    client = EndpointClient()
    out = ["# API inspection\n"]
    for q in QUESTIONS:
        ctx = client.context(q, purpose="inspect")
        chat = client.chat(q, purpose="inspect")
        chunks = parse_context_response(ctx.body)
        answer, chat_chunks, usage = parse_chat_response(chat.body)
        out += [f"## Question: {q}\n",
                f"### /v1/context  status={ctx.status}  latency={ctx.latency_s}s\n",
                "Key structure:\n```", *key_tree(ctx.body), "```\n",
                f"Parsed {len(chunks)} chunks. First 3:\n"]
        for c in chunks[:3]:
            out.append(f"- source=`{c.source}` page={c.page} score={c.score}\n  "
                       f"text: {c.text[:300]!r}\n")
        out += [f"### /v1/chat/completions  status={chat.status}  latency={chat.latency_s}s\n",
                "Key structure:\n```", *key_tree(chat.body), "```\n",
                f"Answer: {answer!r}\n",
                f"Chunks returned with the answer: "
                f"{len(chat_chunks) if chat_chunks else 'NONE - Faithfulness must use /v1/context'}\n",
                f"Usage: {usage}\n",
                "Raw chat JSON (first 1500 chars):\n```json",
                json.dumps(chat.body, indent=1)[:1500], "```\n"]
    out.append(f"\nRequests used so far: {client.requests_sent}")
    path = config.RESULTS / "api_inspection.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
