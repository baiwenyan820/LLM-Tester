from __future__ import annotations

import json
import socket
import time
import unittest
from collections.abc import Callable, Iterator

import httpx

from llm_model_tester.api import (
    CHAT_COMPLETIONS,
    RESPONSES,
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
            ["mock-fast", "mock-slow"],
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
