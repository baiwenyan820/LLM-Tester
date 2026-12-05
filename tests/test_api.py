from __future__ import annotations

import json
import socket
import time
import unittest
from unittest.mock import patch
from collections.abc import Callable, Iterator, Mapping

import httpx

from llm_model_tester.api import (
    CHAT_COMPLETIONS,
    RESPONSES,
    ApiError,
    DiscoveredModel,
    SSEDecoder,
    StreamResult,
    fetch_models,
    measure_stream,
    percentile_nearest_rank,
)
from tests.mock_server import start_server

SSE_STREAM = (
    b": comment\r\n"
    b"event: message\r\n"
    b"data: {\"a\": 1}\r\n"
    b"\r\n"
    b"data: first line\n"
    b"data: second line\n"
    b"\n"
    b"id: 7\r"
    b"retry: 10\r"
    b"data: caf\xc3\xa9 \xf0\x9f\x98\x80\r\n"
    b"\r\n"
    b"data: [DONE]\n\n"
)
SSE_EXPECTED = ['{"a": 1}', "first line\nsecond line", "café 😀", "[DONE]"]


def _event(payload: object) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks


def _mock_client(chunks: list[bytes], status: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers={"content-type": "text/event-stream"},
            stream=_Chunks(chunks),
        )

    return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)


def _measure(
    client: httpx.Client,
    *,
    max_duration_s: float = 10.0,
    max_tokens: int = 8,
    request_usage: bool = False,
    should_stop: Callable[[], bool] = lambda: False,
    protocol: str = CHAT_COMPLETIONS,
    reasoning_fields: Mapping[str, object] | None = None,
) -> StreamResult:
    return measure_stream(
        client,
        base_url="http://mock.local/v1",
        api_key="",
        model="mock-model",
        prompt="Say hi.",
        max_tokens=max_tokens,
        request_usage=request_usage,
        stall_timeout_s=1.0,
        max_duration_s=max_duration_s,
        should_stop=should_stop,
        protocol=protocol,
        reasoning_fields=reasoning_fields,
    )


class SSEDecoderTests(unittest.TestCase):
    def test_every_single_byte_split(self) -> None:
        decoder = SSEDecoder()
        payloads: list[str] = []
        for index in range(len(SSE_STREAM)):
            payloads.extend(decoder.feed(SSE_STREAM[index : index + 1]))
        self.assertEqual(payloads, SSE_EXPECTED)

    def test_every_two_part_split(self) -> None:
        for split in range(len(SSE_STREAM) + 1):
            with self.subTest(split=split):
                decoder = SSEDecoder()
                payloads = decoder.feed(SSE_STREAM[:split])
                payloads.extend(decoder.feed(SSE_STREAM[split:]))
                self.assertEqual(payloads, SSE_EXPECTED)

    def test_utf8_split_at_every_boundary(self) -> None:
        text = "héllo 😀 世界"
        stream = f"data: {text}\r\n\r\n".encode()
        for split in range(len(stream) + 1):
            with self.subTest(split=split):
                decoder = SSEDecoder()
                payloads = decoder.feed(stream[:split])
                payloads.extend(decoder.feed(stream[split:]))
                self.assertEqual(payloads, [text])

    def test_multiline_comment_and_ignored_fields(self) -> None:
        decoder = SSEDecoder()
        payloads = decoder.feed(
            b": keep-alive\n"
            b"data: one\n"
            b"data: two\n"
            b"event: ignored\n"
            b"id: 3\n"
            b"retry: 500\n"
            b"data: three\n"
            b"\n"
            b": another comment\n"
            b"\n"
        )
        self.assertEqual(payloads, ["one\ntwo\nthree"])

    def test_lone_cr_and_crlf_are_single_terminators(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data: a\r"), [])
        self.assertEqual(decoder.feed(b"\r"), ["a"])
        self.assertEqual(decoder.feed(b"data: b\r"), [])
        self.assertEqual(decoder.feed(b"\n\r\n"), ["b"])

    def test_incomplete_trailing_line_is_discarded(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data: partial"), [])
        self.assertEqual(decoder.feed(b" still partial"), [])

    def test_data_value_keeps_extra_leading_spaces(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data:  two spaces\n\n"), [" two spaces"])


class PercentileTests(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(percentile_nearest_rank(values, 50), 20.0)
        self.assertEqual(percentile_nearest_rank(values, 95), 40.0)

    def test_empty(self) -> None:
        self.assertIsNone(percentile_nearest_rank([], 50))


class StreamEdgeCaseTests(unittest.TestCase):
    def test_cancellation_checked_per_chunk(self) -> None:
        chunks = [
            _event({"choices": [{"delta": {"content": "one"}}]}),
            _event({"choices": [{"delta": {"content": "two"}}]}),
        ]
        calls = 0

        def should_stop() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 2

        with _mock_client(chunks) as client:
            result = _measure(client, should_stop=should_stop)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.content, "one")
        self.assertEqual(result.http_status, 200)
        self.assertIsNone(result.error)
        self.assertIsNotNone(result.first_byte_ms)
        self.assertIsNotNone(result.ttft_ms)

    def test_max_duration_exceeded(self) -> None:
        chunk = _event({"choices": [{"delta": {"content": "late"}}]})

        def handler(request: httpx.Request) -> httpx.Response:
            time.sleep(0.02)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_Chunks([chunk]),
            )

        with httpx.Client(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = _measure(client, max_duration_s=0.001)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Max duration exceeded.")
        self.assertEqual(result.http_status, 200)

    def test_timeout_is_mapped(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated read timeout")

        with httpx.Client(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            result = _measure(client)
        self.assertEqual(result.status, "error")
        self.assertIsNotNone(result.error)
        self.assertTrue(result.error.startswith("Timed out: "))

    def test_empty_body(self) -> None:
        with _mock_client([]) as client:
            result = _measure(client)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Empty or invalid response stream.")
        self.assertIsNone(result.first_byte_ms)
        self.assertGreaterEqual(result.total_ms, 0.0)
        self.assertEqual(result.gaps_ms, [])
        self.assertIsNone(result.gap_p50_ms)

    def test_invalid_payloads_only(self) -> None:
        chunks = [b"data: {not json\n\n", b"data: [DONE]\n\n"]
        with _mock_client(chunks) as client:
            result = _measure(client)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Empty or invalid response stream.")
        self.assertEqual(result.content, "")
        self.assertEqual(result.tokens, None)

    def test_unknown_shapes_do_not_crash(self) -> None:
        chunks = [
            _event([]),
            _event("text"),
            _event({"choices": "nope"}),
            _event({"choices": [None]}),
            _event({"choices": [{"delta": None, "finish_reason": None}]}),
            _event({"choices": [{"delta": {"content": 3}}]}),
            _event({"usage": []}),
            b"data: [DONE]\n\n",
        ]
        with _mock_client(chunks) as client:
            result = _measure(client)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Empty response stream.")
        self.assertEqual(result.content, "")
        self.assertIsNone(result.finish_reason)

    def test_reasoning_usage_finish_and_done(self) -> None:
        chunks = [
            _event({"choices": [{"delta": {"reasoning_content": "think "}}]}),
            _event({"choices": [{"delta": {"reasoning": "more"}}]}),
            _event({"choices": [{"delta": {"content": "answer"}}]}),
            _event(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 5},
                }
            ),
            b"data: [DONE]\n\n",
            _event({"choices": [{"delta": {"content": "ignored"}}]}),
        ]
        with _mock_client(chunks) as client:
            result = _measure(client, request_usage=True)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reasoning, "think more")
        self.assertEqual(result.content, "answer")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.tokens, 5)
        self.assertIsNotNone(result.tps)
        self.assertGreater(result.tps, 0.0)
        self.assertEqual(len(result.gaps_ms), 2)
        self.assertEqual(result.http_status, 200)
        self.assertIsNone(result.error)

    def test_http_error_body_is_reported(self) -> None:
        with _mock_client([b'{"error": "bad key"}'], status=401) as client:
            result = _measure(client)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.http_status, 401)
        self.assertIsNotNone(result.error)
        self.assertIn("401", result.error)


class ResponsesStreamTests(unittest.TestCase):
    def test_responses_text_reasoning_usage_and_completion(self) -> None:
        chunks = [
            _event({"type": "response.created"}),
            _event({"type": "response.reasoning_summary_text.delta", "delta": "think "}),
            _event({"type": "response.output_text.delta", "delta": "answer"}),
            _event(
                {
                    "type": "response.completed",
                    "response": {"usage": {"output_tokens": 4}},
                }
            ),
        ]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reasoning, "think ")
        self.assertEqual(result.content, "answer")
        self.assertEqual(result.tokens, 4)
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(len(result.gaps_ms), 1)
        self.assertIsNotNone(result.ttft_ms)
        self.assertEqual(result.http_status, 200)
        self.assertIsNone(result.error)

    def test_responses_incomplete_maps_to_length(self) -> None:
        chunks = [
            _event({"type": "response.output_text.delta", "delta": "partial"}),
            _event(
                {
                    "type": "response.incomplete",
                    "response": {
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "usage": {"output_tokens": 2},
                    },
                }
            ),
        ]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.content, "partial")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.tokens, 2)
        self.assertIsNone(result.error)

    def test_responses_incomplete_other_or_missing_reason(self) -> None:
        for details, expected in (
            ({"reason": "content_filter"}, "content_filter"),
            ({}, "incomplete"),
        ):
            with self.subTest(expected=expected):
                response: dict[str, object] = {"usage": {"output_tokens": 1}}
                if details:
                    response["incomplete_details"] = details
                chunks = [
                    _event({"type": "response.output_text.delta", "delta": "answer"}),
                    _event({"type": "response.incomplete", "response": response}),
                ]
                with _mock_client(chunks) as client:
                    result = _measure(client, protocol=RESPONSES)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.finish_reason, expected)
                self.assertEqual(result.tokens, 1)
                self.assertIsNone(result.error)

    def test_responses_unknown_events_do_not_count_as_output(self) -> None:
        chunks = [
            _event({"type": "response.created"}),
            _event({"type": "response.some_future_event", "delta": "ignored"}),
        ]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "Empty response stream.")
        self.assertEqual(result.content, "")
        self.assertIsNone(result.finish_reason)

    def test_responses_error_event(self) -> None:
        chunks = [_event({"type": "error", "message": "boom"})]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "error")
        self.assertIsNotNone(result.error)
        self.assertIn("boom", result.error)

    def test_responses_failed_event(self) -> None:
        chunks = [
            _event(
                {
                    "type": "response.failed",
                    "response": {"error": {"message": "bad"}},
                }
            )
        ]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "error")
        self.assertIsNotNone(result.error)
        self.assertIn("bad", result.error)

    def test_responses_request_shape(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_Chunks([_event({"type": "response.completed", "response": {}})]),
            )

        with httpx.Client(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            _measure(client, protocol=RESPONSES)
        self.assertEqual(len(captured), 1)
        request = captured[0]
        self.assertEqual(request.url.path, "/v1/responses")
        body = json.loads(request.content)
        self.assertEqual(
            set(body), {"model", "input", "stream", "max_output_tokens"}
        )
        self.assertEqual(body["max_output_tokens"], 8)
        self.assertNotIn("messages", body)
        self.assertNotIn("max_tokens", body)
        self.assertNotIn("stream_options", body)
        self.assertNotIn("reasoning", body)


class DiscoveryEvidenceTests(unittest.TestCase):
    def test_sorted_ids_and_conservative_normalized_claims(self) -> None:
        off = {"supported_efforts": ["none", "high"], "default_effort": "high",
               "default_enabled": True, "mandatory": False, "private": "discard"}
        records = [
            {"id": "off", "reasoning": off}, {"id": "off", "reasoning": off},
            {"id": "off"}, {"id": "on", "reasoning": {"supported_efforts": ["low", "minimal"]}},
            {"id": "plain"}, {"id": "boolean", "reasoning": True},
            {"id": "generic", "supported_parameters": ["reasoning"]},
            {"id": "optional", "reasoning": {"mandatory": False}},
            {"id": "required", "reasoning": {"mandatory": True}},
            {"id": "conflict", "reasoning": {"mandatory": True}},
            {"id": "conflict", "reasoning": {"mandatory": False}},
            {"id": "null", "reasoning": {"supported_efforts": None}},
            {"id": "unknown", "reasoning": {"future": "discard"}}, None, {"id": 42},
        ]
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": records})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            models = fetch_models(client, "http://mock.local/v1", "")
        self.assertEqual([model.id for model in models], sorted({record["id"] for record in records if isinstance(record, dict) and isinstance(record.get("id"), str)}))
        by_id = {model.id: model.reasoning_claims for model in models}
        for model in ("plain", "boolean", "generic", "unknown"):
            self.assertEqual(by_id[model], ())
        self.assertEqual(by_id["off"], ('{"default_effort":"high","default_enabled":true,"mandatory":false,"supported_efforts":["none","high"]}',))
        self.assertEqual(by_id["conflict"], ('{"mandatory":false}', '{"mandatory":true}'))
        self.assertEqual(by_id["null"], ('{"supported_efforts":null}',))
        self.assertEqual(by_id["on"], ('{"supported_efforts":["low","minimal"]}',))

    def test_malformed_fields_preserve_invalid_and_literal_mandatory(self) -> None:
        for key, value in (("supported_efforts", "none"), ("supported_efforts", ["none", 1]),
                           ("default_effort", None), ("default_enabled", 0), ("mandatory", "false")):
            with self.subTest(key=key, value=value):
                metadata = {"mandatory": True, key: value}
                def handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(200, json={"data": [{"id": "bad", "reasoning": metadata}]})
                with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                    model = fetch_models(client, "http://mock.local/v1", "")[0]
                claim = json.loads(model.reasoning_claims[0])
                self.assertIs(claim["invalid"], True)
                if key != "mandatory":
                    self.assertIs(claim["mandatory"], True)
                self.assertNotIn(key, claim)

    def test_invalid_models_and_http_errors_remain_api_errors(self) -> None:
        for status, body in ((200, b"not-json"), (200, b"[]"), (200, b'{"data":{}}'), (403, b"denied")):
            with self.subTest(status=status, body=body):
                def handler(request: httpx.Request) -> httpx.Response:
                    return httpx.Response(status, content=body)
                with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ApiError):
                        fetch_models(client, "http://mock.local/v1", "")


class ReasoningStreamEvidenceTests(unittest.TestCase):
    def test_controlled_requests_and_ordinary_chat_shape(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for fields in (None, {}, {"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}):
                for request_usage in (False, True):
                    with self.subTest(protocol=protocol, fields=fields, usage=request_usage):
                        captured: list[dict[str, object]] = []
                        def handler(request: httpx.Request) -> httpx.Response:
                            captured.append(json.loads(request.content))
                            return httpx.Response(200, stream=_Chunks([]))
                        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                            _measure(client, protocol=protocol, reasoning_fields=fields, request_usage=request_usage)
                        expected: dict[str, object] = {"model": "mock-model", "stream": True}
                        if protocol == RESPONSES:
                            expected.update(input="Say hi.", max_output_tokens=8)
                        else:
                            expected["messages"] = [{"role": "user", "content": "Say hi."}]
                            expected["max_completion_tokens" if fields else "max_tokens"] = 8
                            if request_usage:
                                expected["stream_options"] = {"include_usage": True}
                        expected.update(fields or {})
                        self.assertEqual(captured, [expected])

    def test_request_identity_and_limits_cannot_be_overridden(self) -> None:
        for key in ("model", "messages", "input", "stream", "max_tokens", "max_completion_tokens",
                    "max_output_tokens", "stream_options", "headers", "api_key"):
            with self.subTest(key=key), _mock_client([]) as client:
                with self.assertRaisesRegex(ValueError, "reasoning-related"):
                    _measure(client, reasoning_fields={key: "override"})

    def test_reasoning_counts_never_coerce_unknown_to_zero(self) -> None:
        missing = object()
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for value in (0, 8, missing, None, -1, 1.5, "0", True, False):
                with self.subTest(protocol=protocol, value=value):
                    details = {} if value is missing else {"reasoning_tokens": value}
                    if protocol == CHAT_COMPLETIONS:
                        payload = {"usage": {"completion_tokens_details": details}, "choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}
                    else:
                        payload = {"type": "response.completed", "response": {"usage": {"output_tokens_details": details}}}
                    with _mock_client([_event(payload)]) as client:
                        result = _measure(client, protocol=protocol)
                    expected = value if type(value) is int and value >= 0 else None
                    self.assertEqual(result.reasoning_tokens, expected)
                    self.assertIs(type(result.reasoning_tokens), int if expected is not None else type(None))

    def test_maximum_count_survives_later_zero_or_malformed_usage(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for counts in ((0, 8, 0, None), (8, 0, -1, False)):
                with self.subTest(protocol=protocol, counts=counts):
                    chunks = []
                    for count in counts:
                        if protocol == CHAT_COMPLETIONS:
                            payload = {"usage": {"completion_tokens_details": {"reasoning_tokens": count}}}
                        else:
                            payload = {"type": "response.in_progress", "response": {"usage": {"output_tokens_details": {"reasoning_tokens": count}}}}
                        chunks.append(_event(payload))
                    with _mock_client(chunks) as client:
                        result = _measure(client, protocol=protocol)
                    self.assertEqual(result.reasoning_tokens, 8)
                    self.assertEqual(result.status, "ok")

    def test_text_signals_are_unique_with_zero_count_and_no_answer_inference(self) -> None:
        for key in ("reasoning_content", "reasoning"):
            with self.subTest(key=key):
                chunks = [_event({"choices": [{"delta": {key: "think"}}]}),
                          _event({"choices": [{"delta": {key: " more"}}], "usage": {"completion_tokens_details": {"reasoning_tokens": 0}}})]
                with _mock_client(chunks) as client:
                    result = _measure(client)
                self.assertEqual(result.reasoning_signals, (key,))
                self.assertEqual(result.reasoning, "think more")
                self.assertEqual(result.reasoning_tokens, 0)
        with _mock_client([_event({"choices": [{"delta": {"content": "<think>ordinary answer</think>"}}]})]) as client:
            result = _measure(client)
        self.assertEqual(result.reasoning_signals, ())
        self.assertEqual(result.reasoning, "")

    def test_structured_chat_sources_do_not_retain_private_payloads(self) -> None:
        for detail, source in (({"type": "reasoning.text", "text": "structured thought"}, "reasoning.text"),
                               ({"type": "reasoning.text", "signature": "secret-signature"}, "reasoning.text"),
                               ({"type": "reasoning.summary", "summary": "structured summary"}, "reasoning.summary"),
                               ({"type": "reasoning.encrypted", "data": "secret-encrypted"}, "reasoning.encrypted")):
            with self.subTest(detail=detail):
                chunk = _event({"choices": [{"delta": {"reasoning_details": [detail, detail]}}], "usage": {"completion_tokens_details": {"reasoning_tokens": 0}}})
                with _mock_client([chunk]) as client:
                    result = _measure(client)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.reasoning_signals, (source,))
                self.assertEqual(result.reasoning, "")
                self.assertEqual(result.reasoning_tokens, 0)
                for value in ("secret-signature", "secret-encrypted", "structured thought", "structured summary"):
                    self.assertNotIn(value, repr(result))

    def test_blank_and_malformed_evidence_is_not_reasoning(self) -> None:
        details = [None, "bad", {}, {"type": "reasoning.text", "text": " ", "signature": 3},
                   {"type": "reasoning.summary", "summary": []}, {"type": "reasoning.encrypted", "data": ""}]
        chunks = [_event({"choices": [{"delta": {"reasoning_details": details, "reasoning_content": " ", "reasoning": "\n", "content": "answer"}}]})]
        with _mock_client(chunks) as client:
            result = _measure(client)
        self.assertEqual(result.reasoning_signals, ())
        for item in ({"type": "reasoning", "id": "alone"}, {"type": "reasoning", "summary": []},
                     {"type": "reasoning", "content": "bad", "signature": " ", "encrypted_content": False},
                     {"type": "reasoning", "content": [None, {"text": " "}]}):
            with self.subTest(item=item), _mock_client([_event({"type": "response.output_item.done", "item": item})]) as client:
                result = _measure(client, protocol=RESPONSES)
                self.assertEqual(result.reasoning_signals, ())
                self.assertEqual(result.status, "error")

    def test_responses_item_and_terminal_evidence_without_text_duplication(self) -> None:
        for key, value, source in (("summary", [{"type": "summary_text", "text": "summary"}], "response.reasoning.summary"),
                                   ("content", [{"type": "reasoning_text", "text": "thought"}], "response.reasoning.content"),
                                   ("signature", "private-signature", "response.reasoning.signature"),
                                   ("encrypted_content", "private-encrypted", "response.reasoning.encrypted_content")):
            for event_type in ("response.output_item.added", "response.output_item.done", "response.completed"):
                with self.subTest(key=key, event_type=event_type):
                    item = {"type": "reasoning", key: value}
                    payload = {"type": event_type}
                    if event_type == "response.completed":
                        payload["response"] = {"output": [item]}
                    else:
                        payload["item"] = item
                    with _mock_client([_event(payload)]) as client:
                        result = _measure(client, protocol=RESPONSES)
                    self.assertEqual(result.status, "ok")
                    self.assertEqual(result.reasoning_signals, (source,))
                    self.assertEqual(result.reasoning, "")
                    self.assertEqual(result.content, "")
                    self.assertNotIn("private-signature", repr(result))
                    self.assertNotIn("private-encrypted", repr(result))

    def test_responses_text_delta_sources_keep_original_text_only(self) -> None:
        for event_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            with self.subTest(event_type=event_type):
                chunks = [_event({"type": event_type, "delta": "thought"}), _event({"type": "response.completed", "response": {"output": [{"type": "reasoning", "summary": [{"text": "thought"}]}], "usage": {"output_tokens_details": {"reasoning_tokens": 0}}}})]
                with _mock_client(chunks) as client:
                    result = _measure(client, protocol=RESPONSES)
                self.assertEqual(result.reasoning, "thought")
                self.assertIn(event_type, result.reasoning_signals)
                self.assertEqual(result.reasoning_tokens, 0)

    def test_refusals_are_explicit_not_inferred_from_answer_wording(self) -> None:
        cases = [
            (CHAT_COMPLETIONS, {"choices": [{"delta": {"refusal": "Cannot answer"}}]}, True),
            (CHAT_COMPLETIONS, {"choices": [{"delta": {"refusal": " "}}]}, False),
            (CHAT_COMPLETIONS, {"choices": [{"delta": {"content": "I refuse"}}]}, False),
            (RESPONSES, {"type": "response.refusal.delta", "delta": "Cannot"}, True),
            (RESPONSES, {"type": "response.refusal.done", "refusal": "Cannot answer"}, True),
            (RESPONSES, {"type": "response.refusal.done", "refusal": " "}, False),
            (RESPONSES, {"type": "response.completed", "response": {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "Cannot answer"}]}]}}, True),
        ]
        for protocol, payload, expected in cases:
            with self.subTest(payload=payload), _mock_client([_event(payload)]) as client:
                self.assertIs(_measure(client, protocol=protocol).refused, expected)

    def test_completion_markers_and_finish_reasons_are_independent(self) -> None:
        for finish in ("stop", "length", "content_filter", "refusal"):
            for done in (False, True):
                with self.subTest(finish=finish, done=done):
                    chunks = [_event({"choices": [{"delta": {"content": "partial"}, "finish_reason": finish}]})]
                    if done:
                        chunks.append(b"data: [DONE]\n\n")
                    with _mock_client(chunks) as client:
                        result = _measure(client)
                    self.assertEqual(result.finish_reason, finish)
                    self.assertIs(result.stream_complete, done)
                    self.assertEqual(result.status, "ok")
        for event_type, complete in (("response.completed", True), ("response.incomplete", False), ("response.failed", False)):
            with self.subTest(event_type=event_type):
                chunks = [_event({"type": "response.output_text.delta", "delta": "partial"}), _event({"type": event_type, "response": {}})]
                with _mock_client(chunks) as client:
                    result = _measure(client, protocol=RESPONSES)
                self.assertIs(result.stream_complete, complete)
                self.assertEqual(result.content, "partial")
        with _mock_client([_event({"type": "response.output_text.delta", "delta": "partial"}), b"data: [DONE]\n\n"]) as client:
            self.assertFalse(_measure(client, protocol=RESPONSES).stream_complete)

    def test_evidence_survives_cancellation_timeout_and_failed_events(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            first = ({"choices": [{"delta": {"reasoning_content": "thought"}}], "usage": {"completion_tokens_details": {"reasoning_tokens": 8}}}
                     if protocol == CHAT_COMPLETIONS else {"type": "response.reasoning_text.delta", "delta": "thought", "response": {"usage": {"output_tokens_details": {"reasoning_tokens": 8}}}})
            for outcome in ("cancelled", "timeout", "duration", "failed"):
                with self.subTest(protocol=protocol, outcome=outcome):
                    class InterruptingChunks(httpx.SyncByteStream):
                        def __iter__(self) -> Iterator[bytes]:
                            yield _event(first)
                            if outcome == "timeout":
                                raise httpx.ReadTimeout("interrupted")
                            yield _event({"type": "response.failed", "response": {"error": {"message": "failed"}}})
                    calls = 0
                    def should_stop() -> bool:
                        nonlocal calls
                        calls += 1
                        return outcome == "cancelled" and calls > 1
                    def handler(request: httpx.Request) -> httpx.Response:
                        return httpx.Response(200, stream=InterruptingChunks())
                    with httpx.Client(transport=httpx.MockTransport(handler)) as client, patch("llm_model_tester.api.time") as clock:
                        clock.monotonic.side_effect = [0.0, 0.0, 2.0, 2.0]
                        result = _measure(client, protocol=protocol, should_stop=should_stop, max_duration_s=0.005 if outcome == "duration" else 10)
                    self.assertEqual(result.reasoning_tokens, 8)
                    self.assertEqual(result.reasoning, "thought")
                    self.assertTrue(result.reasoning_signals)
                    self.assertFalse(result.stream_complete)
                    if outcome == "cancelled":
                        self.assertEqual(result.status, "cancelled")
                    elif outcome != "failed" or protocol == RESPONSES:
                        self.assertEqual(result.status, "error")

    def test_malformed_usage_containers_leave_reasoning_unknown(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for usage in (None, [], "bad", {}, {"completion_tokens_details": []},
                          {"completion_tokens_details": None}, {"output_tokens_details": "bad"}):
                with self.subTest(protocol=protocol, usage=usage):
                    payload = ({"usage": usage, "choices": [{"delta": {"content": "answer"}}]}
                               if protocol == CHAT_COMPLETIONS else {"type": "response.completed", "response": {"usage": usage}})
                    with _mock_client([_event(payload)]) as client:
                        result = _measure(client, protocol=protocol)
                    self.assertIsNone(result.reasoning_tokens)

    def test_responses_partial_eof_keeps_evidence_without_completion(self) -> None:
        chunks = [_event({"type": "response.output_text.delta", "delta": "partial"}),
                  _event({"type": "response.output_item.done", "item": {"type": "reasoning", "encrypted_content": "do-not-retain"}})]
        with _mock_client(chunks) as client:
            result = _measure(client, protocol=RESPONSES)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.content, "partial")
        self.assertEqual(result.reasoning_signals, ("response.reasoning.encrypted_content",))
        self.assertFalse(result.stream_complete)
        self.assertIsNone(result.finish_reason)
        self.assertNotIn("do-not-retain", repr(result))

    def test_reasoning_loopback_behaviors_both_protocols(self) -> None:
        for behavior, counts in (("honor", (0, 8)), ("ignore-off", (8, 8)),
                                 ("ignore-on", (0, 0)), ("no-usage", (None, None))):
            server, base_url = start_server(reasoning_behavior=behavior)
            try:
                with httpx.Client(trust_env=False) as client:
                    models = fetch_models(client, base_url, "test-key")
                    self.assertEqual(models[0].id, "mock-fast")
                    self.assertEqual(json.loads(models[0].reasoning_claims[0]), {"supported_efforts": ["none", "high"], "mandatory": False})
                    self.assertEqual(models[1], DiscoveredModel("mock-slow"))
                    for protocol in (CHAT_COMPLETIONS, RESPONSES):
                        for effort, expected in zip(("none", "high"), counts):
                            with self.subTest(behavior=behavior, protocol=protocol, effort=effort):
                                fields = {"reasoning": {"effort": effort}}
                                result = measure_stream(
                                    client, base_url=base_url, api_key="test-key", model="mock-fast",
                                    prompt="Compute.", max_tokens=4096, request_usage=True,
                                    stall_timeout_s=1, max_duration_s=1, protocol=protocol,
                                    reasoning_fields=fields,
                                )
                                self.assertEqual(result.status, "ok")
                                self.assertEqual(result.reasoning_tokens, expected)
                                self.assertEqual(bool(result.reasoning_signals), bool(expected))
                                self.assertEqual(bool(result.reasoning.strip()), bool(expected))
                                self.assertTrue(result.stream_complete)
                                self.assertEqual(result.finish_reason, "stop")
                                self.assertEqual(result.content, "Hello world!")
                                request = server.request_log[-1]
                                self.assertEqual(request["reasoning"], fields["reasoning"])
                                self.assertEqual(request["model"], "mock-fast")
                                self.assertEqual(request["max_output_tokens" if protocol == RESPONSES else "max_completion_tokens"], 4096)
                    self.assertEqual(len(server.request_log), 4)
                    self.assertNotIn("test-key", repr(server.request_log))
            finally:
                server.shutdown()
                server.server_close()

    def test_reasoning_loopback_metadata_can_be_disabled(self) -> None:
        server, base_url = start_server(reasoning_behavior="honor", reasoning_metadata=False)
        try:
            with httpx.Client(trust_env=False) as client:
                self.assertEqual(fetch_models(client, base_url, "test-key"),
                                 [DiscoveredModel("mock-fast"), DiscoveredModel("mock-slow")])
            self.assertEqual(server.request_log, [])
        finally:
            server.shutdown()
            server.server_close()

    def test_http_errors_keep_unknown_telemetry_defaults(self) -> None:
        with _mock_client([b"denied"], status=401) as client:
            result = _measure(client)
        self.assertIsNone(result.reasoning_tokens)
        self.assertEqual(result.reasoning_signals, ())
        self.assertFalse(result.stream_complete)
        self.assertFalse(result.refused)


class MockServerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server, self.base_url = start_server()
        self.client = httpx.Client(trust_env=False)

    def tearDown(self) -> None:
        self.client.close()
        self.server.shutdown()
        self.server.server_close()

    def test_fetch_models(self) -> None:
        self.assertEqual(
            fetch_models(self.client, self.base_url, "test-key"),
            [DiscoveredModel("mock-fast"), DiscoveredModel("mock-slow")],
        )

    def test_measure_stream_success(self) -> None:
        result = measure_stream(
            self.client,
            base_url=self.base_url,
            api_key="test-key",
            model="mock-fast",
            prompt="Say hello.",
            max_tokens=16,
            request_usage=True,
            stall_timeout_s=5.0,
            max_duration_s=10.0,
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.content, "Hello world!")
        self.assertEqual(result.http_status, 200)
        self.assertEqual(result.tokens, 3)
        self.assertIsNotNone(result.first_byte_ms)
        self.assertIsNotNone(result.ttft_ms)
        self.assertIsNotNone(result.tps)
        self.assertIsNotNone(result.gap_p95_ms)
        self.assertEqual(len(result.gaps_ms), 2)
        assert result.first_byte_ms is not None
        assert result.ttft_ms is not None
        self.assertGreaterEqual(result.first_byte_ms, 0.0)
        self.assertLessEqual(result.first_byte_ms, result.ttft_ms)
        self.assertLess(result.ttft_ms, result.total_ms)
        self.assertGreater(result.tps, 0.0)
        self.assertIsNone(result.error)

    def test_measure_responses_success(self) -> None:
        result = measure_stream(
            self.client,
            base_url=self.base_url,
            api_key="test-key",
            model="mock-fast",
            prompt="Say hello.",
            max_tokens=16,
            request_usage=True,
            stall_timeout_s=5.0,
            max_duration_s=10.0,
            protocol=RESPONSES,
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.content, "Hello world!")
        self.assertEqual(result.tokens, 3)
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.http_status, 200)
        self.assertIsNone(result.error)

    def test_wrong_key_returns_error(self) -> None:
        result = measure_stream(
            self.client,
            base_url=self.base_url,
            api_key="wrong-key",
            model="mock-fast",
            prompt="Say hello.",
            max_tokens=16,
            request_usage=True,
            stall_timeout_s=5.0,
            max_duration_s=10.0,
        )
        self.assertEqual(result.status, "error")
        self.assertEqual(result.http_status, 401)
        self.assertIsNotNone(result.error)
        self.assertIn("401", result.error)

    def test_connection_refused_returns_error(self) -> None:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        result = measure_stream(
            self.client,
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="",
            model="mock-fast",
            prompt="Say hello.",
            max_tokens=16,
            request_usage=False,
            stall_timeout_s=1.0,
            max_duration_s=5.0,
        )
        self.assertEqual(result.status, "error")
        self.assertIsNotNone(result.error)
        self.assertTrue(result.error.startswith("Connection failed: "))


if __name__ == "__main__":
    unittest.main()
