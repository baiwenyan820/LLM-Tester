from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

MODELS_PATH = "/models"
CHAT_PATH = "/chat/completions"


class ApiError(Exception):
    pass


@dataclass
class StreamResult:
    status: str
    first_byte_ms: float | None
    ttft_ms: float | None
    total_ms: float
    tokens: int | None
    tps: float | None
    decode_tps: float | None
    gaps_ms: list[float]
    gap_p50_ms: float | None
    gap_p95_ms: float | None
    gap_max_ms: float | None
    content: str
    reasoning: str
    finish_reason: str | None
    http_status: int | None
    error: str | None


def endpoint(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def fetch_models(
    client: httpx.Client, base_url: str, api_key: str, timeout: float = 30.0
) -> list[str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = client.get(endpoint(base_url, MODELS_PATH), headers=headers, timeout=timeout)
    if response.status_code != 200:
        body = response.content.decode("utf-8", "replace")
        message = f"HTTP {response.status_code}"
        if body:
            message += f": {body[:300]}"
        raise ApiError(message)
    try:
        payload = response.json()
    except ValueError:
        raise ApiError("Invalid models response.") from None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ApiError("Invalid models response.")
    ids = [
        item["id"]
        for item in data
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    return sorted(set(ids))


class SSEDecoder:
    def __init__(self) -> None:
        self._line = bytearray()
        self._data: list[str] = []
        self._skip_lf = False

    def feed(self, chunk: bytes) -> list[str]:
        events: list[str] = []
        index = 0
        while index < len(chunk):
            byte = chunk[index]
            if self._skip_lf:
                self._skip_lf = False
                if byte == 0x0A:
                    index += 1
                    continue
            if byte == 0x0A or byte == 0x0D:
                line = self._line.decode("utf-8", "replace")
                self._line.clear()
                if not line:
                    if self._data:
                        events.append("\n".join(self._data))
                        self._data.clear()
                elif not line.startswith(":"):
                    field, separator, value = line.partition(":")
                    if separator and field == "data":
                        self._data.append(value[1:] if value.startswith(" ") else value)
                if byte == 0x0D:
                    self._skip_lf = True
                index += 1
                continue
            self._line.append(byte)
            index += 1
        return events


def percentile_nearest_rank(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(1, math.ceil(p / 100 * len(ordered))) - 1
    return ordered[index]


def _build_result(
    *,
    status: str,
    t0: float,
    first_byte_ms: float | None,
    ttft_ms: float | None,
    gaps_ms: list[float],
    tokens: int | None,
    content: list[str],
    reasoning: list[str],
    finish_reason: str | None,
    http_status: int | None,
    error: str | None,
) -> StreamResult:
    total_ms = (time.monotonic() - t0) * 1000
    tps = tokens / (total_ms / 1000) if tokens is not None and total_ms > 0 else None
    decode_tps = (
        tokens / ((total_ms - ttft_ms) / 1000)
        if tokens is not None and ttft_ms is not None and total_ms > ttft_ms
        else None
    )
    return StreamResult(
        status=status,
        first_byte_ms=first_byte_ms,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        tokens=tokens,
        tps=tps,
        decode_tps=decode_tps,
        gaps_ms=gaps_ms,
        gap_p50_ms=percentile_nearest_rank(gaps_ms, 50),
        gap_p95_ms=percentile_nearest_rank(gaps_ms, 95),
        gap_max_ms=max(gaps_ms) if gaps_ms else None,
        content="".join(content),
        reasoning="".join(reasoning),
        finish_reason=finish_reason,
        http_status=http_status,
        error=error,
    )


def measure_stream(
    client: httpx.Client,
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    request_usage: bool,
    stall_timeout_s: float,
    max_duration_s: float,
    should_stop: Callable[[], bool] = lambda: False,
) -> StreamResult:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
    }
    if request_usage:
        body["stream_options"] = {"include_usage": True}

    t0 = time.monotonic()
    status = "error"
    first_byte_ms: float | None = None
    ttft_ms: float | None = None
    gaps_ms: list[float] = []
    tokens: int | None = None
    content: list[str] = []
    reasoning: list[str] = []
    finish_reason: str | None = None
    http_status: int | None = None
    error: str | None = None
    parsed_events = 0
    has_usage = False
    previous_text_time: float | None = None

    try:
        with client.stream(
            "POST",
            endpoint(base_url, CHAT_PATH),
            json=body,
            headers=headers,
            timeout=httpx.Timeout(stall_timeout_s, connect=10.0),
        ) as response:
            http_status = response.status_code
            if http_status != 200:
                response_body = response.read().decode("utf-8", "replace")
                error = f"HTTP {http_status}: {response_body[:500]}"
                return _build_result(
                    status="error",
                    t0=t0,
                    first_byte_ms=None,
                    ttft_ms=None,
                    gaps_ms=[],
                    tokens=None,
                    content=[],
                    reasoning=[],
                    finish_reason=None,
                    http_status=http_status,
                    error=error,
                )
            decoder = SSEDecoder()
            done = False
            for chunk in response.iter_raw():
                if not chunk:
                    continue
                now = time.monotonic()
                if first_byte_ms is None:
                    first_byte_ms = (now - t0) * 1000
                if should_stop():
                    status = "cancelled"
                    break
                if now - t0 > max_duration_s:
                    error = "Max duration exceeded."
                    break
                for payload in decoder.feed(chunk):
                    if payload == "[DONE]":
                        done = True
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    parsed_events += 1
                    if not isinstance(obj, dict):
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        has_usage = True
                        completion_tokens = usage.get("completion_tokens")
                        if isinstance(completion_tokens, int):
                            tokens = completion_tokens
                    choices = obj.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0]
                    if not isinstance(choice, dict):
                        continue
                    finish = choice.get("finish_reason")
                    if isinstance(finish, str):
                        finish_reason = finish
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    event_text = False
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        content.append(text)
                        event_text = True
                    for key in ("reasoning_content", "reasoning"):
                        thought = delta.get(key)
                        if isinstance(thought, str) and thought:
                            reasoning.append(thought)
                            event_text = True
                    if event_text:
                        if ttft_ms is None:
                            ttft_ms = (now - t0) * 1000
                        if previous_text_time is not None:
                            gaps_ms.append((now - previous_text_time) * 1000)
                        previous_text_time = now
                if done:
                    break
        if status == "error" and error is None:
            if parsed_events == 0:
                error = "Empty or invalid response stream."
            elif not (content or reasoning or finish_reason is not None or has_usage):
                error = "Empty response stream."
            else:
                status = "ok"
    except httpx.ConnectError as exc:
        error = f"Connection failed: {exc}"
    except httpx.TimeoutException as exc:
        error = f"Timed out: {exc}"
    except httpx.HTTPError as exc:
        error = f"HTTP error: {exc}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    return _build_result(
        status=status,
        t0=t0,
        first_byte_ms=first_byte_ms,
        ttft_ms=ttft_ms,
        gaps_ms=gaps_ms,
        tokens=tokens,
        content=content,
        reasoning=reasoning,
        finish_reason=finish_reason,
        http_status=http_status,
        error=error,
    )
