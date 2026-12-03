"""Unit tests: parsing, caching, retry/budget behaviour (no real API calls).

    pytest -q
"""
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from le_eval.endpoint_client import BudgetExceeded, EndpointClient  # noqa: E402
from le_eval.parsing import (looks_like_refusal, normalise_name,  # noqa: E402
                             parse_chat_response, parse_context_response)
import mock_server  # noqa: E402


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mock_server.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def make_client(server, tmp_path, budget=50):
    return EndpointClient(server, mock_server.KEY, log_path=tmp_path / "log.jsonl",
                          counter_path=tmp_path / "count.json", budget=budget,
                          retry_waits=(0, 0))


# ---------------------------------------------------------------- parsing
def test_parse_bedrock_shape():
    body = {"retrievalResults": [{"content": {"text": "hello"},
                                  "location": {"s3Location": {"uri": "s3://b/papers/ReAct.pdf"}},
                                  "score": 0.5}]}
    chunks = parse_context_response(body)
    assert len(chunks) == 1 and chunks[0].text == "hello"
    assert chunks[0].source.endswith("ReAct.pdf") and chunks[0].score == 0.5


def test_parse_generic_shapes():
    assert parse_context_response({"contexts": ["a", "b"]})[1].text == "b"
    assert parse_context_response([{"page_content": "x", "metadata": {"source": "f.pdf"}}])[0]\
        .source == "f.pdf"
    assert parse_context_response({"error": "nope"}) == []


def test_parse_chat():
    body = {"choices": [{"message": {"content": "answer"}}], "citations": [{"text": "c"}]}
    ans, chunks, _ = parse_chat_response(body)
    assert ans == "answer" and chunks[0].text == "c"
    assert parse_chat_response({"choices": [{"message": {"content": "a"}}]})[1] is None


def test_helpers():
    assert normalise_name("s3://kb/papers/Re%20Act_v2.PDF") == "re act v2"
    assert looks_like_refusal("I don't know; the provided documents do not mention this.")
    assert not looks_like_refusal("ReAct was evaluated on HotpotQA.")


# ---------------------------------------------------------------- client
def test_cache_prevents_second_request(server, tmp_path):
    c = make_client(server, tmp_path)
    r1 = c.context("What is ReAct?", purpose="t")
    r2 = c.context("What is ReAct?", purpose="t")
    assert r1.status == 200 and r2.from_cache and c.requests_sent == 1
    c2 = make_client(server, tmp_path)          # cache survives a restart
    assert c2.context("What is ReAct?", purpose="t").from_cache
    assert c2.context("What is ReAct?", purpose="t", variant=1).from_cache is False
    assert c2.requests_sent == 2


def test_errors_are_recorded(server, tmp_path):
    c = make_client(server, tmp_path)
    assert c.call("/v1/context", {"query": "x"}, auth=None, retry=False).status == 401
    assert c.call("/v1/context", raw_body="{bad", retry=False).status == 400
    assert c.call("/v1/context", {"query": ""}, retry=False).status == 400


def test_budget_stops(server, tmp_path):
    c = make_client(server, tmp_path, budget=1)
    c.context("one", purpose="t")
    with pytest.raises(BudgetExceeded):
        c.context("two", purpose="t")


def test_endpoint_file_names_map_by_row_number():
    from le_eval.docs import DocMapper, load_document_list
    m = DocMapper(load_document_list())
    assert m.source_to_doc("175 - WOLF.pdf") == "D175"            # list Num is 174!
    assert m.source_to_doc("111 - Apodex 1.1 Scaling Agentic Intelligence.pdf") == "D111"
    assert m.source_to_doc("037 - ReAct.pdf") == "D017"           # duplicate -> canonical
    assert m.raw_doc_id("037 - ReAct.pdf") == "D037"
