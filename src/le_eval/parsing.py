"""Turn endpoint JSON into simple Python objects.

We do not know the exact response schema in advance (black box!), so the parsers try the
common shapes: OpenAI chat completions, AWS Bedrock Knowledge Base `retrievalResults`
(the endpoint uses Titan + Nova, so it is probably Bedrock), and generic lists of chunks.
Run scripts/01_inspect_api.py first and, if needed, adjust CONTEXT_LIST_KEYS below.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

CONTEXT_LIST_KEYS = ["retrievalResults", "contexts", "context", "chunks", "results",
                     "documents", "sources", "citations", "data", "retrieved_contexts"]
TEXT_KEYS = ["text", "content", "chunk", "page_content", "passage", "snippet", "body"]
SOURCE_KEYS = ["x-amz-bedrock-kb-source-uri", "source_uri", "source", "uri", "url", "s3Location",
               "location", "file", "filename", "file_name", "document", "document_id", "doc_id",
               "title", "name"]
PAGE_KEYS = ["x-amz-bedrock-kb-document-page-number", "page", "page_number", "page_no"]
SCORE_KEYS = ["score", "similarity", "relevance_score", "distance"]


@dataclass
class Chunk:
    text: str
    source: str | None = None
    page: Any = None
    score: float | None = None

    @property
    def chunk_id(self) -> str:
        """Stable id from the text itself (used to compare retrievals)."""
        return hashlib.md5(self.text.strip().encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------- helpers
def _find_key(obj: Any, keys: list[str], depth: int = 0) -> Any:
    """Depth-first search for the first matching key (also inside nested dicts)."""
    if depth > 5 or not isinstance(obj, dict):
        return None
    for k in keys:
        if k in obj and obj[k] not in (None, "", [], {}):
            return obj[k]
    for v in obj.values():
        if isinstance(v, dict):
            found = _find_key(v, keys, depth + 1)
            if found is not None:
                return found
    return None


def _as_text(v: Any) -> str | None:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        t = _find_key(v, TEXT_KEYS)
        return t if isinstance(t, str) else None
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        return "\n".join(v)
    return None


def _as_source(v: Any) -> str | None:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        s = _find_key(v, ["uri", "url", "x-amz-bedrock-kb-source-uri", "source", "path", "key"])
        return s if isinstance(s, str) else None
    return None


def _item_to_chunk(item: Any) -> Chunk | None:
    if isinstance(item, str):
        return Chunk(text=item)
    if not isinstance(item, dict):
        return None
    text = None
    for k in TEXT_KEYS:
        if k in item:
            text = _as_text(item[k])
            if text:
                break
    if not text:
        return None
    source = None
    for k in SOURCE_KEYS:
        found = _find_key(item, [k])
        source = _as_source(found)
        if source:
            break
    page = _find_key(item, PAGE_KEYS)
    score = _find_key(item, SCORE_KEYS)
    try:
        score = float(score) if score is not None else None
    except (TypeError, ValueError):
        score = None
    return Chunk(text=text, source=source, page=page, score=score)


def _find_chunk_list(obj: Any, depth: int = 0) -> list | None:
    if depth > 4:
        return None
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in CONTEXT_LIST_KEYS:
            if k in obj:
                v = obj[k]
                if isinstance(v, list):
                    return v
                if isinstance(v, dict):
                    inner = _find_chunk_list(v, depth + 1)
                    if inner is not None:
                        return inner
                if isinstance(v, str):
                    return [v]
    return None


# --------------------------------------------------------------------- public API
def parse_context_response(body: Any) -> list[Chunk]:
    items = _find_chunk_list(body) or []
    chunks = [_item_to_chunk(i) for i in items]
    return [c for c in chunks if c is not None and c.text.strip()]


def parse_chat_response(body: Any) -> tuple[str | None, list[Chunk] | None, dict | None]:
    """Returns (answer_text, chunks_returned_with_answer_or_None, usage)."""
    if not isinstance(body, dict):
        return (body if isinstance(body, str) else None), None, None
    answer = None
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        answer = msg.get("content")
        if answer is None:
            answer = choices[0].get("text")
    # Look for sources returned together with the answer (top level or inside the message).
    chunks = None
    for container in (body, (choices or [{}])[0].get("message", {}) if choices else {}):
        if not isinstance(container, dict):
            continue
        for k in ("context", "contexts", "citations", "sources", "retrieved_contexts",
                  "retrievalResults", "documents"):
            if k in container and container[k]:
                parsed = parse_context_response({k: container[k]})
                if parsed:
                    chunks = parsed
                    break
        if chunks:
            break
    return answer, chunks, body.get("usage")


# --------------------------------------------------------------------- source -> doc id
def normalise_name(s: str) -> str:
    s = unquote(s or "")
    s = PurePosixPath(s.split("?")[0]).name or s
    s = re.sub(r"\.(pdf|html?|txt|md|docx?)$", "", s, flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


REFUSAL_PATTERNS = re.compile(
    r"(i (do not|don't|cannot|can't) (know|find|answer)|not (contain|include|mention|provide)|"
    r"no (relevant |specific )?information|unable to (find|answer)|"
    r"(isn't|is not) (mentioned|covered|available)|outside (the|my) (scope|knowledge)|"
    r"the (provided |given )?(context|documents?|sources?) (do|does) not)", re.I)


def looks_like_refusal(answer: str | None) -> bool:
    return bool(answer) and bool(REFUSAL_PATTERNS.search(answer[:600]))
