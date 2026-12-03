"""Lehmus AI models (University of Oulu): judge LLMs and the embedding model.

Only reachable from the university network / VPN. These calls do NOT count toward the
endpoint's 1,000-request limit, but we still cache everything and keep parallelism low.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import OpenAI

from . import config
from .io_utils import append_jsonl, read_jsonl, stable_hash

EMBED_MAX_CHARS = 1500   # the embedding model accepts max 512 tokens (~4 chars/token, margin)


class CachedJudge:
    """Plain chat calls (question generation, behaviour judging) with a JSONL cache."""

    def __init__(self, which: str = "big", cache_name: str | None = None):
        s = config.lehmus_settings()
        self.model = s[which]
        self.which = which
        self.client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], timeout=300)
        self.cache_path = config.CACHE / f"{cache_name or 'judge'}_{which}.jsonl"
        self._cache = {r["key"]: r["output"] for r in read_jsonl(self.cache_path)}

    def complete(self, prompt: str, system: str | None = None, temperature: float = 0.0,
                 tag: str = "") -> str:
        key = stable_hash({"m": self.model, "p": prompt, "s": system, "t": temperature,
                           "tag": tag})
        if key in self._cache:
            return self._cache[key]
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msgs,
                                                        temperature=temperature)
                out = r.choices[0].message.content or ""
                break
            except Exception as e:  # network / 5xx: back off politely
                if attempt == 3:
                    raise
                print(f"  Lehmus error ({e.__class__.__name__}), retrying in {10 * (attempt + 1)}s")
                time.sleep(10 * (attempt + 1))
        append_jsonl(self.cache_path, {"key": key, "model": self.model, "output": out})
        self._cache[key] = out
        return out

    def complete_json(self, prompt: str, system: str | None = None, tag: str = "") -> dict | None:
        """Ask for JSON; tolerate ```json fences and text around the object."""
        for i in range(2):
            raw = self.complete(prompt + ("\n\nReturn ONLY valid JSON." if i else ""),
                                system=system, tag=f"{tag}|{i}")
            obj = extract_json(raw)
            if obj is not None:
                return obj
        return None


def extract_json(text: str) -> Any:
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


# --------------------------------------------------------------------- Ragas wiring
def ragas_llm(which: str = "big", max_workers: int = 4, bypass_n: bool = False,
              cache_tag: str = ""):
    """Ragas LLM wrapper around a Lehmus chat model (OpenAI-compatible)."""
    from langchain_openai import ChatOpenAI
    from ragas.cache import DiskCacheBackend
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    s = config.lehmus_settings()
    llm = ChatOpenAI(model=s[which], base_url=s["base_url"], api_key=s["api_key"],
                     temperature=0, timeout=300, max_retries=2)
    rc = RunConfig(max_workers=max_workers, timeout=600, max_retries=3, max_wait=60)
    cache = DiskCacheBackend(cache_dir=str(config.CACHE / f"ragas_{which}{cache_tag}"))
    return LangchainLLMWrapper(llm, run_config=rc, cache=cache, bypass_n=bypass_n), rc


def ragas_embeddings():
    """Ragas embeddings wrapper around the Lehmus embedding model, truncating long inputs."""
    from langchain_core.embeddings import Embeddings
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import LangchainEmbeddingsWrapper

    s = config.lehmus_settings()

    class LehmusEmbeddings(Embeddings):
        def __init__(self):
            self.client = OpenAI(base_url=s["base_url"], api_key=s["api_key"], timeout=120)

        def _embed(self, texts: list[str]) -> list[list[float]]:
            texts = [t[:EMBED_MAX_CHARS] if t else " " for t in texts]
            r = self.client.embeddings.create(model=s["embed"], input=texts)
            return [d.embedding for d in r.data]

        def embed_documents(self, texts):
            return self._embed(list(texts))

        def embed_query(self, text):
            return self._embed([text])[0]

    cache = DiskCacheBackend(cache_dir=str(config.CACHE / "ragas_embed"))
    return LangchainEmbeddingsWrapper(LehmusEmbeddings(), cache=cache)
