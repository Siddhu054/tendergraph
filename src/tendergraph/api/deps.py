"""Shared application state, rate limiting and upload scanning."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException, Request

from tendergraph.api.db import MetaDB
from tendergraph.config import Settings
from tendergraph.factory import App


class ApiState:
    def __init__(self, app: App) -> None:
        self.app = app
        self.settings: Settings = app.settings
        self.db = MetaDB(self.settings.state_dir / "meta.db")
        # One worker: parsing and embedding are memory-hungry, and stores see one writer.
        self.jobs = ThreadPoolExecutor(1, thread_name_prefix="jobs")
        self.queries = ThreadPoolExecutor(4, thread_name_prefix="query")
        self.eval_status: dict[str, str] = {"status": "idle", "detail": ""}
        self.limiter = RateLimiter(self.settings.rate_limit_per_minute)


class RateLimiter:
    """Sliding one-minute window per client address."""

    def __init__(self, per_minute: int) -> None:
        self.limit = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= t - 60:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(t)
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= t - 60]:
                    del self._hits[k]
            return True


def get_state(request: Request) -> ApiState:
    return request.app.state.tg


def rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    if not get_state(request).limiter.check(client):
        raise HTTPException(429, "Too many requests; try again in a minute.")


def clamav_scan(data: bytes, host: str, port: int) -> str | None:
    """Return the signature name if ClamAV flags the data, else None."""
    with socket.create_connection((host, port), timeout=30) as s:
        s.sendall(b"zINSTREAM\0")
        for i in range(0, len(data), 1 << 16):
            part = data[i : i + (1 << 16)]
            s.sendall(struct.pack("!L", len(part)) + part)
        s.sendall(struct.pack("!L", 0))
        reply = s.recv(4096).decode(errors="replace").strip("\0\n ")
    if reply.endswith("FOUND"):
        return reply.removeprefix("stream: ").removesuffix(" FOUND")
    if not reply.endswith("OK"):
        raise RuntimeError(f"unexpected ClamAV reply: {reply[:80]}")
    return None
