from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx

MODELS_PATH = "/models"
CHAT_PATH = "/chat/completions"
CHAT_COMPLETIONS = "chat-completions"
RESPONSES = "openai-responses"
PROTOCOLS = (CHAT_COMPLETIONS, RESPONSES)
RESPONSES_PATH = "/responses"


class ApiError(Exception):
    pass


@dataclass(frozen=True)
class DiscoveredModel:
    id: str
    reasoning_claims: tuple[str, ...] = ()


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
    reasoning_tokens: int | None = None
    reasoning_signals: tuple[str, ...] = ()
    stream_complete: bool = False
    refused: bool = False


def endpoint(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def fetch_models(
    client: httpx.Client, base_url: str, api_key: str, timeout: float = 30.0
) -> list[DiscoveredModel]:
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
    claims: dict[str, set[str]] = {}
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        model_claims = claims.setdefault(item["id"], set())
        metadata = item.get("reasoning")
        if not isinstance(metadata, dict):
            continue
        claim: dict[str, object] = {}
        for key in ("supported_efforts", "default_effort", "default_enabled", "mandatory"):
            if key not in metadata:
                continue
            value = metadata[key]
            if key == "supported_efforts":
                valid = value is None or (
                    isinstance(value, list) and all(isinstance(effort, str) for effort in value)
                )
            elif key == "default_effort":
                valid = isinstance(value, str)
            else:
                valid = type(value) is bool
            if valid:
                claim[key] = value
            else:
                claim["invalid"] = True
        if claim:
            model_claims.add(json.dumps(claim, sort_keys=True, separators=(",", ":")))
    return [DiscoveredModel(model, tuple(sorted(claims[model]))) for model in sorted(claims)]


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
    reasoning_tokens: int | None = None,
    reasoning_signals: tuple[str, ...] = (),
    stream_complete: bool = False,
    refused: bool = False,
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
        reasoning_tokens=reasoning_tokens,
        reasoning_signals=reasoning_signals,
        stream_complete=stream_complete,
        refused=refused,
    )


def _message(value: object) -> str | None:
    if isinstance(value, dict):
        message = value.get("message")
        if isinstance(message, str) and message:
            return message
    return None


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
    protocol: str = CHAT_COMPLETIONS,
    reasoning_fields: Mapping[str, object] | None = None,
) -> StreamResult:
    allowed = {"reasoning", "reasoning_effort", "thinking", "enable_thinking", "chat_template_kwargs"}
    if reasoning_fields and not set(reasoning_fields).issubset(allowed):
        raise ValueError("Only reasoning-related request fields are allowed.")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if protocol == RESPONSES:
        path = RESPONSES_PATH
        body: dict[str, object] = {
            "model": model,
            "input": prompt,
            "stream": True,
            "max_output_tokens": max_tokens,
        }
    else:
        path = CHAT_PATH
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens" if reasoning_fields else "max_tokens": max_tokens,
            "stream": True,
        }
        if request_usage:
            body["stream_options"] = {"include_usage": True}
    if reasoning_fields:
        body.update(reasoning_fields)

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

    def note_text(now: float) -> None:
        nonlocal ttft_ms, previous_text_time
        if ttft_ms is None:
            ttft_ms = (now - t0) * 1000
        if previous_text_time is not None:
            gaps_ms.append((now - previous_text_time) * 1000)
        previous_text_time = now
    reasoning_tokens: int | None = None
    reasoning_signals: list[str] = []
    stream_complete = False
    refused = False

    def nonblank(value: object) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def signal(source: str) -> None:
        if source not in reasoning_signals:
            reasoning_signals.append(source)

    def note_reasoning_usage(usage: object, details_key: str) -> None:
        nonlocal reasoning_tokens
        if not isinstance(usage, dict):
            return
        details = usage.get(details_key)
        value = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if type(value) is int and value >= 0:
            reasoning_tokens = value if reasoning_tokens is None else max(reasoning_tokens, value)

    def note_response_item(item: object) -> None:
        nonlocal refused
        if not isinstance(item, dict):
            return
        for key in ("content", "summary"):
            parts = item.get(key)
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "refusal" and nonblank(part.get("refusal")):
                    refused = True
                if item.get("type") == "reasoning" and nonblank(part.get("text")):
                    signal("response.reasoning." + key)
        if item.get("type") == "reasoning":
            for key in ("signature", "encrypted_content"):
                if nonblank(item.get(key)):
                    signal("response.reasoning." + key)

    try:
        with client.stream(
            "POST",
            endpoint(base_url, path),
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
                        if protocol == CHAT_COMPLETIONS:
                            stream_complete = True
                        done = True
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    parsed_events += 1
                    if not isinstance(obj, dict):
                        continue
                    if protocol == RESPONSES:
                        event_type = obj.get("type")
                        response = obj.get("response")
                        if not isinstance(response, dict):
                            response = {}
                        note_reasoning_usage(response.get("usage"), "output_tokens_details")
                        output = response.get("output")
                        if isinstance(output, list):
                            for item in output:
                                note_response_item(item)
                        if event_type in ("response.output_item.added", "response.output_item.done"):
                            note_response_item(obj.get("item"))
                        if event_type in ("response.refusal.delta", "response.refusal.done"):
                            if nonblank(obj.get("delta")) or nonblank(obj.get("refusal")):
                                refused = True
                        if event_type == "response.output_text.delta":
                            text = obj.get("delta")
                            if isinstance(text, str) and text:
                                content.append(text)
                                note_text(now)
                        elif event_type in (
                            "response.reasoning_summary_text.delta",
                            "response.reasoning_text.delta",
                        ):
                            thought = obj.get("delta")
                            if isinstance(thought, str) and thought:
                                reasoning.append(thought)
                                note_text(now)
                                if nonblank(thought):
                                    signal(event_type)
                        elif event_type in ("response.completed", "response.incomplete"):
                            if event_type == "response.completed":
                                finish_reason = "stop"
                                stream_complete = True
                            else:
                                details = response.get("incomplete_details")
                                reason = (
                                    details.get("reason")
                                    if isinstance(details, dict)
                                    else None
                                )
                                if reason == "max_output_tokens":
                                    finish_reason = "length"
                                elif isinstance(reason, str) and reason:
                                    finish_reason = reason
                                else:
                                    finish_reason = "incomplete"
                            usage = response.get("usage")
                            if isinstance(usage, dict):
                                output_tokens = usage.get("output_tokens")
                                if isinstance(output_tokens, int):
                                    tokens = output_tokens
                                    has_usage = True
                            done = True
                        elif event_type == "response.failed":
                            error = (
                                _message(response.get("error"))
                                or _message(obj)
                                or "Responses request failed."
                            )
                            done = True
                        elif event_type == "error":
                            error = (
                                _message(obj.get("error"))
                                or _message(obj)
                                or "Responses stream error."
                            )
                            done = True
                        if done:
                            break
                        continue
                    usage = obj.get("usage")
                    note_reasoning_usage(usage, "completion_tokens_details")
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
                    if nonblank(delta.get("refusal")):
                        refused = True
                    details = delta.get("reasoning_details")
                    if isinstance(details, list):
                        for detail in details:
                            if not isinstance(detail, dict):
                                continue
                            kind = detail.get("type")
                            if kind == "reasoning.text" and (
                                nonblank(detail.get("text")) or nonblank(detail.get("signature"))
                            ):
                                signal(kind)
                            elif kind == "reasoning.summary" and nonblank(detail.get("summary")):
                                signal(kind)
                            elif kind == "reasoning.encrypted" and nonblank(detail.get("data")):
                                signal(kind)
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
                            if nonblank(thought):
                                signal(key)
                    if event_text:
                        note_text(now)
                if done:
                    break
        if status == "error" and error is None:
            if parsed_events == 0:
                error = "Empty or invalid response stream."
            elif not (content or reasoning or reasoning_signals or refused or finish_reason is not None or has_usage or reasoning_tokens is not None):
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
        reasoning_tokens=reasoning_tokens,
        reasoning_signals=tuple(reasoning_signals),
        stream_complete=stream_complete,
        refused=refused,
    )
