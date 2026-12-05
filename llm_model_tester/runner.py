from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from typing import Protocol

import httpx

from .api import CHAT_COMPLETIONS, StreamResult, measure_stream


@dataclass(frozen=True)
class RunConfig:
    prompt: str
    max_tokens: int
    runs: int
    stall_timeout_s: float
    max_duration_s: float
    request_usage: bool
    protocol: str = CHAT_COMPLETIONS


@dataclass
class RunRecord:
    model: str
    run_index: int
    result: StreamResult


@dataclass
class Progress:
    kind: str
    model: str | None = None
    run_index: int | None = None
    completed: int = 0
    total: int = 0
    record: RunRecord | None = None
    reason: str = ""


@dataclass
class ModelSummary:
    model: str
    attempted: int
    ok: int
    first_byte_ms: float | None
    ttft_ms: float | None
    total_ms: float | None
    tps: float | None
    gap_p95_ms: float | None
    tokens: float | None


class Measure(Protocol):
    def __call__(
        self,
        client: httpx.Client,
        *,
        base_url: str,
        api_key: str,
        model: str,
        protocol: str,
        prompt: str,
        max_tokens: int,
        request_usage: bool,
        stall_timeout_s: float,
        max_duration_s: float,
        should_stop: Callable[[], bool],
    ) -> StreamResult: ...


def run_queue(
    client: httpx.Client,
    models: list[str],
    *,
    base_url: str,
    api_key: str,
    config: RunConfig,
    emit: Callable[[Progress], None],
    stop: threading.Event,
    measure: Measure = measure_stream,
) -> None:
    total = len(models) * config.runs
    completed = 0
    for run_index in range(1, config.runs + 1):
        for model in models:
            if stop.is_set():
                emit(Progress("queue_done", completed=completed, total=total, reason="stopped"))
                return
            emit(Progress("run_started", model, run_index, completed, total))
            result = measure(
                client,
                base_url=base_url,
                api_key=api_key,
                model=model,
                protocol=config.protocol,
                prompt=config.prompt,
                max_tokens=config.max_tokens,
                request_usage=config.request_usage,
                stall_timeout_s=config.stall_timeout_s,
                max_duration_s=config.max_duration_s,
                should_stop=stop.is_set,
            )
            record = RunRecord(model, run_index, result)
            completed += 1
            emit(Progress("run_finished", model, run_index, completed, total, record))
            if result.http_status in (401, 403):
                emit(Progress("queue_done", completed=completed, total=total, reason="auth"))
                return
            if stop.is_set() or result.status == "cancelled":
                emit(Progress("queue_done", completed=completed, total=total, reason="stopped"))
                return
    reason = "stopped" if stop.is_set() else "completed"
    emit(Progress("queue_done", completed=completed, total=total, reason=reason))


def summarize(records: list[RunRecord], models: list[str]) -> list[ModelSummary]:
    grouped: dict[str, list[StreamResult]] = {model: [] for model in models}
    for record in records:
        grouped.setdefault(record.model, []).append(record.result)

    summaries: list[ModelSummary] = []
    for model, results in grouped.items():
        successful = [result for result in results if result.status == "ok"]

        def metric(name: str) -> float | None:
            values = [value for result in successful if (value := getattr(result, name)) is not None]
            return float(median(values)) if values else None

        summaries.append(
            ModelSummary(
                model=model,
                attempted=len(results),
                ok=len(successful),
                first_byte_ms=metric("first_byte_ms"),
                ttft_ms=metric("ttft_ms"),
                total_ms=metric("total_ms"),
                tps=metric("tps"),
                gap_p95_ms=metric("gap_p95_ms"),
                tokens=metric("tokens"),
            )
        )
    return summaries
