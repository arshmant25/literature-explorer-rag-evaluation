"""Polite, cached client for the LiteratureExplorer endpoint.

What it guarantees (the assignment's rules):
* at most MAX_PARALLEL requests in flight (a semaphore)
* on 429/502/503/504 or a network error: wait 5s, 15s, 30s before retrying - never a tight loop
* every real HTTP attempt is counted; we stop at REQUEST_BUDGET
* every final response is appended to raw_responses/endpoint_calls.jsonl, which doubles as the
  cache: the same (route, payload, variant) is never sent twice.

Use `variant` to deliberately repeat a request (e.g. consistency tests): variant=0 is the normal
call, variant=1,2,... are repeats with their own cache entries.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from . import config
from .io_utils import append_jsonl, read_json, read_jsonl, stable_hash, write_json


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CallRecord:
    key: str
    route: str
    method: str
    payload: Any
    purpose: str
    variant: int
    status: int | None
    body: Any
    latency_s: float | None
    attempts: int
    timestamp: str
    error: str | None = None
    from_cache: bool = field(default=False)

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("from_cache", None)
        return d


class EndpointClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        log_path: Path = config.ENDPOINT_LOG,
        counter_path: Path = config.REQUEST_COUNTER,
        max_parallel: int = config.MAX_PARALLEL,
        budget: int = config.REQUEST_BUDGET,
        retry_waits: tuple = config.RETRY_WAITS,
        timeout: int = config.TIMEOUT_S,
    ):
        if base_url is None or api_key is None:
            base_url, api_key = config.endpoint_settings()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.log_path = Path(log_path)
        self.counter_path = Path(counter_path)
        self.budget = budget
        self.retry_waits = retry_waits
        self.timeout = timeout
        self._sem = threading.BoundedSemaphore(max_parallel)
        self._count_lock = threading.Lock()
        self._cache: dict[str, dict] = {
            r["key"]: r for r in read_jsonl(self.log_path)
            if r.get("status") is not None and r["status"] not in config.RETRY_STATUSES
        }
        self.session = requests.Session()

    # ------------------------------------------------------------------ counter
    @property
    def requests_sent(self) -> int:
        return int(read_json(self.counter_path, {"sent": 0})["sent"])

    def _count_one(self) -> None:
        with self._count_lock:
            sent = self.requests_sent
            if sent >= self.budget:
                raise BudgetExceeded(
                    f"Request budget reached ({sent}/{self.budget}). Nothing was sent."
                )
            write_json(self.counter_path, {"sent": sent + 1, "budget": self.budget,
                                           "updated": _now()})

    # ------------------------------------------------------------------ main API
    def context(self, query: str, purpose: str, variant: int = 0) -> CallRecord:
        return self.call("/v1/context", {"query": query}, purpose=purpose, variant=variant)

    def chat(self, question: str, purpose: str, variant: int = 0,
             extra: dict | None = None) -> CallRecord:
        payload = {"messages": [{"role": "user", "content": question}]}
        payload.update(extra or {})
        return self.call("/v1/chat/completions", payload, purpose=purpose, variant=variant)

    def call(
        self,
        route: str,
        payload: Any = None,
        purpose: str = "",
        variant: int = 0,
        method: str = "POST",
        raw_body: str | None = None,
        headers: dict | None = None,
        auth: str | None = "default",
        retry: bool = True,
        use_cache: bool = True,
    ) -> CallRecord:
        """Send one request (or return it from the cache).

        raw_body: send this exact string instead of JSON (for malformed-JSON tests)
        headers:  extra/override headers (for error tests)
        auth:     "default" = real key, None = no Authorization header, other str = that key
        """
        key_obj = {"route": route, "method": method, "payload": payload, "raw_body": raw_body,
                   "headers": headers, "auth": auth if auth in ("default", None) else "custom",
                   "variant": variant}
        key = stable_hash(key_obj)
        if use_cache and key in self._cache:
            rec = CallRecord(**{k: v for k, v in self._cache[key].items()
                                if k in CallRecord.__dataclass_fields__})
            rec.from_cache = True
            return rec

        h = {"Content-Type": "application/json"}
        if auth == "default":
            h["Authorization"] = f"Bearer {self.api_key}"
        elif auth is not None:
            h["Authorization"] = f"Bearer {auth}"
        h.update(headers or {})
        data = raw_body if raw_body is not None else (
            json.dumps(payload) if payload is not None else None)

        attempts, status, body, err, latency = 0, None, None, None, None
        waits = list(self.retry_waits) if retry else []
        while True:
            self._count_one()
            attempts += 1
            with self._sem:
                t0 = time.perf_counter()
                try:
                    resp = self.session.request(method, self.base_url + route, data=data,
                                                headers=h, timeout=self.timeout)
                    latency = time.perf_counter() - t0
                    status = resp.status_code
                    try:
                        body = resp.json()
                    except ValueError:
                        body = resp.text[:5000]
                    err = None
                except requests.RequestException as e:
                    latency = time.perf_counter() - t0
                    status, body, err = None, None, f"{type(e).__name__}: {e}"[:500]
            retryable = status in config.RETRY_STATUSES or status is None
            if retryable and waits:
                time.sleep(waits.pop(0))
                continue
            break

        rec = CallRecord(key=key, route=route, method=method,
                         payload=payload if raw_body is None else {"raw_body": raw_body[:2000]},
                         purpose=purpose, variant=variant, status=status, body=body,
                         latency_s=round(latency, 4) if latency is not None else None,
                         attempts=attempts, timestamp=_now(), error=err)
        # Network failures / exhausted retries are logged but not cached, so they can be retried.
        if status is not None and status not in config.RETRY_STATUSES:
            self._cache[key] = rec.to_dict()
        append_jsonl(self.log_path, rec.to_dict())
        return rec


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
