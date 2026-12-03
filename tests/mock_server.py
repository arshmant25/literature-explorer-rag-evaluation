"""A tiny fake of the LiteratureExplorer endpoint (and of Lehmus) for dry runs and tests.

    python tests/mock_server.py --port 8765 --mode endpoint
    python tests/mock_server.py --port 8766 --mode lehmus

Then point .env to http://127.0.0.1:8765 to test the scripts without using the real budget.
The response shapes are GUESSES (Bedrock-KB-like); the real endpoint may differ.
"""
import argparse
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "test-key"
DOCS = [("papers/ReAct.pdf", "ReAct interleaves reasoning traces and task-specific actions. "
         "We evaluate on HotpotQA, FEVER, ALFWorld and WebShop."),
        ("papers/HyDE.pdf", "HyDE uses InstructGPT to write a hypothetical document and Contriever "
         "to encode it; no relevance labels are needed."),
        ("papers/WebArena.pdf", "WebArena has 812 tasks. The best GPT-4 agent reaches 14.41% "
         "success while humans reach 78.24%."),
        ("papers/Reflexion.pdf", "Reflexion reaches 91% pass@1 on HumanEval.")]


def fake_from_schema(prompt_json: str):
    """Build a random but schema-valid object from the JSON Schema inside a Ragas prompt."""
    text = json.loads(prompt_json)[-1]["content"] if prompt_json.startswith("[") else prompt_json
    marker = "as specified in JSON Schema:\n"
    if marker not in text:
        return {}
    raw = text.split(marker, 1)[1]
    schema, _ = json.JSONDecoder().raw_decode(raw)
    defs = schema.get("$defs", {})
    rng = random.Random(len(text))

    def make(s):
        if "$ref" in s:
            return make(defs[s["$ref"].split("/")[-1]])
        if "anyOf" in s:
            return make(s["anyOf"][0])
        t = s.get("type")
        if t == "object":
            return {k: make(v) for k, v in s.get("properties", {}).items()}
        if t == "array":
            return [make(s["items"]) for _ in range(2)]
        if t == "integer":
            return rng.choice([0, 1, 1])
        if t == "number":
            return rng.random()
        if t == "boolean":
            return rng.choice([True, False])
        return "mock statement"
    return make(schema)


class Handler(BaseHTTPRequestHandler):
    mode = "endpoint"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(405, {"error": "Method not allowed"})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        if self.mode == "endpoint" and self.headers.get("Authorization") != f"Bearer {KEY}":
            return self._send(401, {"error": "Unauthorized"})
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "Invalid JSON"})
        if self.mode == "lehmus":
            return self.lehmus(data)
        if self.path == "/v1/context":
            q = data.get("query")
            if not isinstance(q, str) or not q.strip():
                return self._send(400, {"error": "query must be a non-empty string"})
            return self._send(200, {"retrievalResults": self.retrieve(q)})
        if self.path == "/v1/chat/completions":
            msgs = data.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return self._send(422, {"error": "messages required"})
            q = str(msgs[-1].get("content", ""))
            top = self.retrieve(q)[0]["content"]["text"]
            return self._send(200, {"id": "x", "object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": f"Based on the "
                 f"documents: {top}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30}})
        return self._send(404, {"error": "Not found"})

    def retrieve(self, q):
        words = set(q.lower().split())
        scored = sorted(DOCS, key=lambda d: -len(words & set(d[1].lower().split())))
        return [{"content": {"text": t, "type": "TEXT"},
                 "location": {"s3Location": {"uri": f"s3://kb/{f}"}, "type": "S3"},
                 "metadata": {"x-amz-bedrock-kb-source-uri": f"s3://kb/{f}",
                              "x-amz-bedrock-kb-document-page-number": 2},
                 "score": round(0.9 - i * 0.1, 2)} for i, (f, t) in enumerate(scored[:3])]

    def lehmus(self, data):
        if self.path.endswith("/embeddings"):
            inp = data["input"] if isinstance(data["input"], list) else [data["input"]]
            return self._send(200, {"object": "list", "model": data.get("model"), "data": [
                {"object": "embedding", "index": i,
                 "embedding": [random.Random(hash(t) % 1000).random() for _ in range(16)]}
                for i, t in enumerate(inp)], "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        prompt = json.dumps(data.get("messages", []))
        if "Choose exactly one label" in prompt:
            content = json.dumps({"label": "declined", "reason": "mock"})
        elif "Write ONE" in prompt:
            content = json.dumps({"question": "What success rate does WebArena report for GPT-4?",
                                  "reference_answer": "14.41%.",
                                  "evidence_quote": "The best GPT-4 agent reaches 14.41% success"})
        elif "Answer each check" in prompt:
            content = json.dumps({"clear": True, "answerable": True, "reference_correct": True,
                                  "not_trivial": True, "comment": "ok"})
        else:
            content = json.dumps(fake_from_schema(prompt))   # Ragas prompts: schema-valid dummy
        n = data.get("n", 1) or 1
        return self._send(200, {"id": "m", "object": "chat.completion", "model": data.get("model"),
                                "choices": [{"index": i, "message": {"role": "assistant",
                                                                     "content": content},
                                             "finish_reason": "stop"} for i in range(n)],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                          "total_tokens": 2}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mode", choices=["endpoint", "lehmus"], default="endpoint")
    a = ap.parse_args()
    Handler.mode = a.mode
    print(f"mock {a.mode} on http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
