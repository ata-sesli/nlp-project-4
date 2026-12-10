"""Shared loop for every script that calls a judge: rate limit, worker threads, quota stop.

Each finished call is written to the log at once (append + fsync), so a stopped run loses nothing:
run the same command again and it continues where it stopped.
"""
from __future__ import annotations

import threading
import time

from .providers.base import QuotaExhausted

# Errors worth trying again on the next run (network, server, rate limit). Bad answers are not retried
# unless --retry-errors is given, because they are a real result of the judge.
TRANSIENT_PREFIXES = ("connection", "api_status_5", "api_status_429", "api_status_408", "jev_error")


def is_transient(error: str | None) -> bool:
    return bool(error) and error.startswith(TRANSIENT_PREFIXES)


class RateLimiter:
    """At most `rpm` call starts per minute, shared by all threads (0 = no limit)."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_t)
            self.next_t = start + self.interval
        if start > now:
            time.sleep(start - now)


def run_jobs(jobs: list, work, on_result, rpm: float = 0, workers: int = 1, max_calls: int | None = None,
             quota_waits: int = 3, quota_sleep: float = 65.0, progress_every: int = 10) -> tuple[int, str | None]:
    """Run work(job) for each job and pass the result to on_result(job, result) (called under a lock).

    If the provider keeps saying "too many requests", wait `quota_sleep` seconds and try again, up to
    `quota_waits` times in a row; then stop cleanly (the daily free quota is probably used up).
    Returns (number of finished jobs, stop reason or None).
    """
    todo = list(jobs)[:max_calls] if max_calls else list(jobs)
    limiter = RateLimiter(rpm)
    lock = threading.Lock()
    stop = threading.Event()
    state = {"next": 0, "done": 0, "reason": None}

    def next_job():
        with lock:
            if stop.is_set() or state["next"] >= len(todo):
                return None
            job = todo[state["next"]]
            state["next"] += 1
            return job

    def worker():
        while True:
            job = next_job()
            if job is None:
                return
            waits = 0
            while True:
                limiter.wait()
                try:
                    result = work(job)
                    break
                except QuotaExhausted as e:
                    waits += 1
                    if waits > quota_waits or stop.is_set():
                        with lock:
                            state["reason"] = state["reason"] or f"rate limit or daily quota reached: {str(e)[:300]}"
                        stop.set()
                        return
                    print(f"[rate limit] waiting {quota_sleep:.0f} s, try {waits}/{quota_waits}", flush=True)
                    time.sleep(quota_sleep)
            with lock:
                on_result(job, result)
                state["done"] += 1
                if state["done"] % progress_every == 0 or state["done"] == len(todo):
                    print(f"  {state['done']}/{len(todo)} done", flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        stop.set()
        state["reason"] = "stopped by the user (Ctrl+C)"
        for t in threads:
            t.join(timeout=60)
    return state["done"], state["reason"]
