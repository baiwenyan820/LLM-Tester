from __future__ import annotations

import threading
import unittest
from collections.abc import Callable
from dataclasses import replace

import httpx

from llm_model_tester.api import RESPONSES, StreamResult
from llm_model_tester.runner import Progress, RunConfig, RunRecord, run_queue, summarize
from tests.mock_server import start_server


def result(status: str = "ok", http_status: int | None = 200) -> StreamResult:
    return StreamResult(
        status=status,
        first_byte_ms=10.0,
        ttft_ms=20.0,
        total_ms=100.0,
        tokens=3,
        tps=30.0,
        decode_tps=37.5,
        gap_p50_ms=10.0,
        gap_p95_ms=20.0,
        gap_max_ms=20.0,
        content="Hello world!" if status == "ok" else "",
        reasoning="",
        finish_reason="stop" if status == "ok" else None,
        http_status=http_status,
        error=None if status == "ok" else status,
    )


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = httpx.Client(trust_env=False)
        self.addCleanup(self.client.close)
        self.config = RunConfig("Test prompt", 12, 2, 5.0, 30.0, True)
        self.stop = threading.Event()
        self.events: list[Progress] = []
        self.calls: list[str] = []
        self.protocols: list[str] = []
        self.response: Callable[[str], StreamResult] = lambda model: result()

    def measure(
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
    ) -> StreamResult:
        self.assertIs(client, self.client)
        self.assertEqual(base_url, "http://example.test/v1")
        self.assertEqual(api_key, "test-key")
        self.assertEqual(prompt, self.config.prompt)
        self.assertEqual(max_tokens, self.config.max_tokens)
        self.assertEqual(request_usage, self.config.request_usage)
        self.assertEqual(stall_timeout_s, self.config.stall_timeout_s)
        self.assertEqual(max_duration_s, self.config.max_duration_s)
        self.assertEqual(should_stop(), self.stop.is_set())
        self.assertEqual(protocol, self.config.protocol)
        self.calls.append(model)
        self.protocols.append(protocol)
        return self.response(model)

    def queue(
        self,
        models: list[str],
        emit: Callable[[Progress], None] | None = None,
    ) -> None:
        run_queue(
            self.client,
            models,
            base_url="http://example.test/v1",
            api_key="test-key",
            config=self.config,
            emit=self.events.append if emit is None else emit,
            stop=self.stop,
            measure=self.measure,
        )

    def test_run_major_order_and_progress(self) -> None:
        self.queue(["m1", "m2"])
        self.assertEqual(self.calls, ["m1", "m2", "m1", "m2"])
        self.assertEqual(
            [event.kind for event in self.events],
            ["run_started", "run_finished"] * 4 + ["queue_done"],
        )
        started = [event for event in self.events if event.kind == "run_started"]
        finished = [event for event in self.events if event.kind == "run_finished"]
        self.assertEqual([event.completed for event in started], [0, 1, 2, 3])
        self.assertEqual([event.completed for event in finished], [1, 2, 3, 4])
        self.assertEqual([event.run_index for event in finished], [1, 1, 2, 2])
        self.assertTrue(all(event.total == 4 for event in self.events))
        self.assertEqual(
            [(event.record.model, event.record.run_index) for event in finished if event.record],
            [("m1", 1), ("m2", 1), ("m1", 2), ("m2", 2)],
        )
        self.assertEqual(self.events[-1].reason, "completed")
        self.assertFalse(self.client.is_closed)

    def test_stop_after_first_record(self) -> None:
        def emit(event: Progress) -> None:
            self.events.append(event)
            if event.kind == "run_finished":
                self.stop.set()

        for status in (200, 401, 403):
            with self.subTest(status=status):
                self.stop.clear()
                self.calls.clear()
                self.events.clear()
                self.protocols.clear()
                first_result = (
                    result() if status == 200
                    else replace(result("error", status), error=f"HTTP {status}: denied")
                )
                self.response = lambda model: first_result
                self.queue(["m1", "m2"], emit)
                self.assertEqual(self.calls, ["m1"])
                self.assertEqual(
                    [event.kind for event in self.events],
                    ["run_started", "run_finished", "queue_done"],
                )
                self.assertEqual(self.events[1].record, RunRecord("m1", 1, first_result))
                self.assertEqual(self.events[-1].reason, "stopped")
                self.assertEqual(self.events[-1].completed, 1)
                self.assertEqual(self.events[-1].total, 4)

    def test_pre_stopped_queue_makes_no_request(self) -> None:
        self.stop.set()
        self.queue(["m1", "m2"])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [Progress("queue_done", completed=0, total=4, reason="stopped")])

    def test_auth_errors_continue_remaining_requests(self) -> None:
        for status in (401, 403):
            for runs in (1, 2):
                for all_denied in (False, True):
                    with self.subTest(status=status, runs=runs, all_denied=all_denied):
                        self.calls.clear()
                        self.events.clear()
                        self.protocols.clear()
                        self.config = replace(self.config, runs=runs)
                        denied = replace(result("error", status), error=f"HTTP {status}: denied")
                        healthy = result()
                        self.response = lambda model: denied if model == "m1" or all_denied else healthy
                        self.queue(["m1", "m2"])
                        total = 2 * runs
                        self.assertEqual(self.calls, ["m1", "m2"] * runs)
                        self.assertEqual(
                            [event.kind for event in self.events],
                            ["run_started", "run_finished"] * total + ["queue_done"],
                        )
                        started = [event for event in self.events if event.kind == "run_started"]
                        finished = [event for event in self.events if event.kind == "run_finished"]
                        records = [event.record for event in finished if event.record is not None]
                        expected_order = [
                            (model, run_index)
                            for run_index in range(1, runs + 1)
                            for model in ("m1", "m2")
                        ]
                        self.assertEqual(
                            [(record.model, record.run_index) for record in records], expected_order,
                        )
                        self.assertEqual(
                            [(event.model, event.run_index) for event in started], expected_order,
                        )
                        self.assertEqual([event.completed for event in started], list(range(total)))
                        self.assertEqual([event.completed for event in finished], list(range(1, total + 1)))
                        self.assertTrue(all(event.total == total for event in self.events))
                        for record in records:
                            if record.model == "m1" or all_denied:
                                self.assertEqual(record.result.status, "error")
                                self.assertEqual(record.result.http_status, status)
                                self.assertEqual(record.result.error, f"HTTP {status}: denied")
                                self.assertEqual(record.result, denied)
                            else:
                                self.assertEqual(record.result.status, "ok")
                                self.assertEqual(record.result, healthy)
                        terminal = [event for event in self.events if event.kind == "queue_done"]
                        self.assertEqual(len(terminal), 1)
                        self.assertEqual(
                            (terminal[0].reason, terminal[0].completed, terminal[0].total),
                            ("completed", total, total),
                        )

    def test_final_emit_stop_is_not_completed(self) -> None:
        self.config = replace(self.config, runs=1)

        def emit(event: Progress) -> None:
            self.events.append(event)
            if event.kind == "run_finished":
                self.stop.set()

        self.queue(["m1"], emit)
        self.assertEqual(self.events[-1].reason, "stopped")
        self.assertEqual(self.events[-1].completed, 1)
        self.assertEqual(self.events[-1].total, 1)

    def test_final_cancelled_result_is_not_completed(self) -> None:
        self.config = replace(self.config, runs=1)
        self.response = lambda model: result("cancelled")
        self.queue(["m1"])
        self.assertFalse(self.stop.is_set())
        self.assertEqual(self.events[-1].reason, "stopped")
        self.assertEqual(self.events[-1].completed, 1)
        record = self.events[-2].record
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record.result.status, "cancelled")

    def test_cancelled_result_aborts_remaining_requests(self) -> None:
        self.response = lambda model: result("cancelled")
        self.queue(["m1", "m2"])
        self.assertEqual(self.calls, ["m1"])
        self.assertEqual(self.events[-1].reason, "stopped")

    def test_final_measure_stop_is_not_completed(self) -> None:
        self.config = replace(self.config, runs=1)

        def response(model: str) -> StreamResult:
            self.stop.set()
            return result()

        self.response = response
        self.queue(["m1"])
        self.assertEqual(self.events[-1].reason, "stopped")

    def test_protocol_is_passed_to_measure(self) -> None:
        self.config = replace(self.config, runs=1, protocol=RESPONSES)
        self.queue(["m1"])
        self.assertEqual(self.protocols, [RESPONSES])

    def test_empty_queue_finishes_without_requests(self) -> None:
        self.queue([])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [Progress("queue_done", reason="completed")])

    def test_summary_uses_only_successful_non_missing_values(self) -> None:
        first = result()
        second = replace(
            first, first_byte_ms=30.0, ttft_ms=60.0, total_ms=300.0,
            tps=10.0, gap_p95_ms=40.0, tokens=4,
        )
        missing = replace(
            first, first_byte_ms=None, ttft_ms=None, tps=None,
            gap_p95_ms=None, tokens=None, total_ms=200.0,
        )
        failed = replace(
            first, status="error", first_byte_ms=999.0, ttft_ms=999.0,
            total_ms=999.0, tps=999.0, gap_p95_ms=999.0, tokens=999,
        )
        records = [
            RunRecord("m1", 1, first), RunRecord("m1", 2, second),
            RunRecord("m1", 3, missing), RunRecord("m1", 4, failed),
            RunRecord("failed", 1, failed), RunRecord("extra", 1, first),
            RunRecord("m1", 5, replace(failed, status="cancelled")),
        ]
        summaries = summarize(records, ["m1", "unrun", "failed", "m1"])
        self.assertEqual([summary.model for summary in summaries], ["m1", "unrun", "failed", "extra"])
        summary = summaries[0]
        self.assertEqual((summary.attempted, summary.ok), (5, 3))
        self.assertEqual(summary.first_byte_ms, 20.0)
        self.assertEqual(summary.ttft_ms, 40.0)
        self.assertEqual(summary.total_ms, 200.0)
        self.assertEqual(summary.tps, 20.0)
        self.assertEqual(summary.gap_p95_ms, 30.0)
        self.assertEqual(summary.tokens, 3.5)
        self.assertIsInstance(summary.tokens, float)
        for summary, attempted in ((summaries[1], 0), (summaries[2], 1)):
            self.assertEqual((summary.attempted, summary.ok), (attempted, 0))
            self.assertIsNone(summary.first_byte_ms)
            self.assertIsNone(summary.ttft_ms)
            self.assertIsNone(summary.total_ms)
            self.assertIsNone(summary.tps)
            self.assertIsNone(summary.gap_p95_ms)
            self.assertIsNone(summary.tokens)
        self.assertEqual((summaries[3].attempted, summaries[3].ok), (1, 1))
        self.assertEqual(summarize([], []), [])

    def test_real_http_queue(self) -> None:
        server, base_url = start_server()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        run_queue(
            self.client,
            ["mock-fast", "mock-slow"],
            base_url=base_url,
            api_key="test-key",
            config=self.config,
            emit=self.events.append,
            stop=self.stop,
        )
        records = [event.record for event in self.events if event.record is not None]
        self.assertEqual(
            [(record.model, record.run_index) for record in records],
            [("mock-fast", 1), ("mock-slow", 1), ("mock-fast", 2), ("mock-slow", 2)],
        )
        for record in records:
            with self.subTest(model=record.model, run=record.run_index):
                measured = record.result
                self.assertEqual(measured.status, "ok")
                self.assertEqual(measured.http_status, 200)
                self.assertEqual(measured.content, "Hello world!")
                self.assertEqual(measured.tokens, 3)
                self.assertIsNotNone(measured.first_byte_ms)
                self.assertIsNotNone(measured.ttft_ms)
                self.assertGreater(measured.total_ms, 0)
                self.assertIsNotNone(measured.tps)
                self.assertIsNotNone(measured.gap_p95_ms)
                assert measured.first_byte_ms is not None and measured.ttft_ms is not None
                assert measured.tps is not None and measured.gap_p95_ms is not None
                self.assertLessEqual(measured.first_byte_ms, measured.ttft_ms)
                self.assertLess(measured.ttft_ms, measured.total_ms)
                self.assertGreater(measured.tps, 0)
                self.assertGreater(measured.gap_p95_ms, 0)
        self.assertEqual(self.events[-1].reason, "completed")
        self.assertEqual(self.events[-1].completed, 4)


if __name__ == "__main__":
    unittest.main()
