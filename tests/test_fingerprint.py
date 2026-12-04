from __future__ import annotations

import json
import os
import subprocess
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from llm_model_tester import fingerprint
from llm_model_tester.fingerprint import (
    Candidate,
    DetectionConfig,
    DetectionProgress,
    DetectionRound,
    FingerprintSession,
    ModelDetection,
    build_command,
    build_env,
    detector_problem,
    parse_report,
)


CONFIG = DetectionConfig(rounds=2, timeout_s=120)


def candidate(model: str = "bank-first", score: float = 0.1, probability: float | None = 0.75) -> dict:
    return {
        "model": model, "display_name": model.title(), "family_name": "Reference family",
        "score": score, "probability": probability,
    }


def scored_round(index: int = 1, label: str = "Calibrated ranking") -> dict:
    return {
        "index": index,
        "samples": [{"state": "complete"} for _ in range(3)],
        "analysis": {
            "used_outputs": 3,
            "evidence": {"label": label, "reason": "Closed-set probability within the reference bank."},
            "results": [candidate(), candidate("bank-second", 0.9, 0.25)],
        },
    }


def report(rounds: list | None = None, **fields) -> str:
    return json.dumps({
        "schema": "fpd-detection-v1", "requested_rounds": 2, "cancelled": False,
        "bank": {"models": 140}, "rounds": [scored_round()] if rounds is None else rounds,
        **fields,
    })


def parsed(rounds: list | None = None, **fields) -> ModelDetection:
    return parse_report("selected-model", report(rounds, **fields), "", 0, 2)


class CommandTests(unittest.TestCase):
    def test_exact_command_keeps_credentials_out_of_argv(self) -> None:
        env = build_env("https://endpoint.test/v1", "secret-key", "selected-model", {})
        command = build_command(CONFIG)
        self.assertEqual(command, [
            "node", str(fingerprint.FPD_SCRIPT), "detect", "--api", "cc", "--count", "3",
            "--parallel", "1", "--repeat", "2", "--timeout", "120", "--json", "--no-update-check",
        ])
        self.assertNotIn(env["API_KEY"], command)
        self.assertNotIn(env["BASE_URL"], command)
        self.assertNotIn(env["MODEL"], command)
        self.assertEqual(
            fingerprint.FPD_SCRIPT,
            Path(fingerprint.__file__).resolve().parent.parent / "node_modules/lmfpd/bin/fpd.js",
        )

    def test_environment_overrides_without_mutating_parent(self) -> None:
        parent = {"KEEP": "yes", "API_KEY": "parent-key", "BASE_URL": "parent-url", "MODEL": "parent-model"}
        before = parent.copy()
        env = build_env("https://endpoint.test/v1", "secret-key", "selected-model", parent)
        self.assertEqual(parent, before)
        self.assertEqual(env, {
            "KEEP": "yes", "API_KEY": "secret-key", "BASE_URL": "https://endpoint.test/v1", "MODEL": "selected-model",
        })
        self.assertIsNot(env, parent)

    def test_default_environment_is_copied(self) -> None:
        with patch.dict(os.environ, {"FP_TEST_KEEP": "kept", "API_KEY": "old-key"}):
            before = dict(os.environ)
            env = build_env("url", "new-key", "model")
            self.assertEqual(dict(os.environ), before)
            self.assertEqual(env["FP_TEST_KEEP"], "kept")
            self.assertEqual(env["API_KEY"], "new-key")

    def test_empty_base_environment_does_not_inherit_parent(self) -> None:
        self.assertEqual(build_env("url", "key", "model", {}), {
            "BASE_URL": "url", "API_KEY": "key", "MODEL": "model",
        })

    def test_missing_node_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value=None), patch.object(Path, "is_file") as is_file:
            self.assertEqual(detector_problem(), "Fingerprint detector requires Node.js 22+ on PATH.")
            is_file.assert_not_called()

    def test_missing_detector_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value="/usr/bin/node"), patch.object(Path, "is_file", return_value=False):
            self.assertEqual(
                detector_problem(),
                "Fingerprint detector is not installed. Run pnpm install in llm-model-tester.",
            )

    def test_installed_detector_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value="/usr/bin/node"), patch.object(Path, "is_file", return_value=True):
            self.assertIsNone(detector_problem())


class ReportTests(unittest.TestCase):
    def test_calibrated_report_preserves_returned_order_and_evidence(self) -> None:
        result = parsed()
        self.assertIsNone(result.error)
        self.assertEqual(result.model, "selected-model")
        self.assertEqual(result.requested_rounds, 2)
        self.assertEqual(result.bank_models, 140)
        self.assertEqual(result.scored_rounds, 1)
        self.assertIs(type(result.scored_rounds), int)
        self.assertEqual(result.confidence_status, "75%")
        round_ = result.rounds[0]
        self.assertIsInstance(result.rounds, tuple)
        self.assertIsInstance(round_.candidates, tuple)
        self.assertEqual(round_.label, "Calibrated ranking")
        self.assertEqual(round_.reason, "Closed-set probability within the reference bank.")
        self.assertEqual((round_.index, round_.used_outputs, round_.sample_count), (1, 3, 3))
        self.assertEqual(round_.candidates, (
            Candidate("bank-first", "Bank-First", "Reference family", 0.1, 0.75),
            Candidate("bank-second", "Bank-Second", "Reference family", 0.9, 0.25),
        ))

    def test_all_candidates_retained_without_top_k_or_sorting(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [candidate(f"candidate-{index}", index, None) for index in range(140)]
        self.assertEqual(
            [entry.model for entry in parsed([round_]).rounds[0].candidates],
            [f"candidate-{index}" for index in range(140)],
        )

    def test_partial_report_preserves_null_probability(self) -> None:
        round_ = scored_round(label="Partial sample ranking")
        round_["analysis"]["used_outputs"] = 1
        round_["analysis"]["results"] = [candidate(probability=None)]
        result = parsed([round_])
        self.assertEqual(result.confidence_status, "Partial")
        self.assertEqual(result.rounds[0].used_outputs, 1)
        self.assertIsNone(result.rounds[0].candidates[0].probability)

    def test_uncalibrated_label_never_displays_probability(self) -> None:
        result = parsed([scored_round(label="Uncalibrated ranking")])
        self.assertEqual(result.confidence_status, "Uncalibrated")

    def test_calibrated_label_without_probability_is_uncalibrated(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [candidate(probability=None)]
        self.assertEqual(parsed([round_]).confidence_status, "Uncalibrated")

    def test_auth_sample_errors_are_preserved_without_status_field(self) -> None:
        for status in (401, 403):
            with self.subTest(status=status):
                round_ = {"index": 1, "error": "No valid samples.", "samples": [
                    {}, {"error": f"HTTP {status}: denied"}, {"error": ""},
                ]}
                result = parsed([round_])
                self.assertEqual(result.rounds[0].sample_errors, ((2, f"HTTP {status}: denied"),))
                self.assertEqual(result.rounds[0].label, "Not scored")
                self.assertEqual(result.rounds[0].reason, "No valid samples.")
                self.assertTrue(result.auth_error)
                self.assertEqual(result.confidence_status, "Failed")

    def test_auth_detection_only_uses_sample_error_prefixes(self) -> None:
        result = parsed([{"samples": [{"error": "Unexpected HTTP 401"}], "error": "HTTP 403"}])
        self.assertFalse(result.auth_error)

    def test_cancelled_json_is_parsed_despite_exit_143(self) -> None:
        result = parse_report("model", report([], cancelled=True), "terminated", 143, 2)
        self.assertIsNone(result.error)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.confidence_status, "Stopped")

    def test_valid_json_is_parsed_despite_exit_1(self) -> None:
        result = parse_report("model", report(), "Error: ignored", 1, 2)
        self.assertIsNone(result.error)
        self.assertEqual(result.scored_rounds, 1)

    def test_latest_scored_round_skips_later_failed_round(self) -> None:
        result = parsed([
            scored_round(1), scored_round(2, "Partial sample ranking"),
            {"index": 3, "samples": [{"error": "Too few numbers."}], "error": "No ranking."},
        ], requested_rounds=3)
        self.assertEqual(result.scored_rounds, 2)
        self.assertEqual(result.latest_scored_round.index, 2)
        self.assertEqual(result.confidence_status, "Partial")
        self.assertEqual(replace(result, cancelled=True).confidence_status, "Partial")

    def test_unscored_round_uses_explicit_unscored_contract(self) -> None:
        round_ = scored_round(label="Not like a language model reply")
        round_["analysis"]["results"] = []
        round_["analysis"]["used_outputs"] = 2
        result = parsed([round_])
        self.assertEqual(result.rounds[0].label, "Not scored")
        self.assertEqual(result.rounds[0].reason, "No ranking was produced.")
        self.assertEqual(result.rounds[0].used_outputs, 2)
        self.assertEqual(result.confidence_status, "Not scored")

    def test_scored_not_model_evidence_status(self) -> None:
        self.assertEqual(
            parsed([scored_round(label="Not like a language model reply")]).confidence_status,
            "Not a model reply",
        )

    def test_invalid_json_uses_first_error_line(self) -> None:
        result = parse_report("model", "not json", "warning\n Error: permission denied \nError: other error\ntrailer", 1, 4)
        self.assertEqual(result.error, "permission denied")
        self.assertEqual(result.requested_rounds, 4)
        self.assertEqual(result.rounds, ())

    def test_invalid_json_stderr_fallbacks(self) -> None:
        for stderr, expected in (("\nfirst\n last line\n", "last line"), ("\n ", "Detector exited with status 7.")):
            with self.subTest(stderr=stderr):
                self.assertEqual(parse_report("model", "", stderr, 7, 1).error, expected)

    def test_invalid_schema_and_rounds_never_echo_raw_report(self) -> None:
        for payload in ([], None, "secret-json", {"schema": "wrong", "secret": "secret-json"},
                        {"schema": "fpd-detection-v1"}, {"schema": "fpd-detection-v1", "rounds": {}}):
            with self.subTest(payload=payload):
                result = parse_report("model", json.dumps(payload), "", 0, 2)
                self.assertTrue(result.error)
                self.assertNotIn("secret-json", result.error)
                self.assertEqual(result.rounds, ())

    def test_missing_optional_fields(self) -> None:
        result = parse_report("model", json.dumps({"schema": "fpd-detection-v1", "rounds": [{}]}), "", 0, 4)
        self.assertEqual(result.requested_rounds, 4)
        self.assertIsNone(result.bank_models)
        self.assertFalse(result.cancelled)
        self.assertEqual(result.rounds, (DetectionRound(1, "Not scored", "No ranking was produced.", 0, 0, ()),))

    def test_malformed_optional_top_level_fields_use_safe_defaults(self) -> None:
        for fields in (
            {"requested_rounds": "2", "cancelled": "false", "bank": []},
            {"requested_rounds": None, "cancelled": 1, "bank": {"models": "140"}},
            {"requested_rounds": -1, "bank": {"models": True}},
            {"requested_rounds": 0, "bank": {"models": -3}},
            {"requested_rounds": True, "bank": {"models": None}},
        ):
            with self.subTest(fields=fields):
                result = parsed([], **fields)
                self.assertEqual(result.requested_rounds, 2)
                self.assertIsNone(result.bank_models)
                self.assertFalse(result.cancelled)

    def test_malformed_optional_round_fields_use_defaults(self) -> None:
        round_ = scored_round()
        round_.update(index="bad", error=["bad"])
        round_["samples"] = [{"error": False}, {"error": {"bad": "value"}}, {}]
        round_["analysis"].update(used_outputs=True, evidence=["bad"])
        result = parsed([round_])
        self.assertIsNone(result.error)
        self.assertEqual(result.rounds[0].index, 1)
        self.assertEqual(result.rounds[0].used_outputs, 0)
        self.assertEqual(result.rounds[0].sample_errors, ())
        self.assertIsNone(result.rounds[0].error)
        self.assertEqual(result.confidence_status, "Uncalibrated")

    def test_malformed_candidate_entries_are_skipped_without_reordering(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [
            candidate("first"), None, "wrong", {}, candidate("", 1),
            {"model": 9, "score": 1}, {"model": "missing-score"},
            candidate("string-score", "1"), candidate("bool-score", True),
            candidate("nan-score", float("nan")), candidate("infinite-score", float("inf")),
            candidate("huge-score", 10 ** 400), candidate("last", -0.5, 0.1),
        ]
        result = parsed([round_])
        self.assertIsNone(result.error)
        self.assertEqual([entry.model for entry in result.rounds[0].candidates], ["first", "last"])
        self.assertEqual(result.rounds[0].candidates[-1].score, -0.5)

    def test_malformed_candidate_optional_fields_do_not_drop_candidate(self) -> None:
        for probability in (None, "0.5", True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(probability=probability):
                round_ = scored_round()
                round_["analysis"]["results"] = [{
                    "model": "kept", "score": 1, "display_name": [], "family_name": False,
                    "probability": probability,
                }]
                self.assertEqual(parsed([round_]).rounds[0].candidates, (Candidate("kept", "kept", "", 1.0, None),))

    def test_probability_boundaries_are_retained(self) -> None:
        for probability, expected in ((0, "0%"), (1, "100%")):
            with self.subTest(probability=probability):
                round_ = scored_round()
                round_["analysis"]["results"] = [candidate(probability=probability)]
                self.assertEqual(parsed([round_]).confidence_status, expected)

    def test_all_malformed_candidates_produce_unscored_round(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [None, {}]
        result = parsed([round_])
        self.assertIsNone(result.error)
        self.assertEqual(result.rounds[0].candidates, ())
        self.assertEqual(result.rounds[0].label, "Not scored")
        self.assertEqual(result.confidence_status, "Not scored")

    def test_malformed_round_is_readable_model_failure(self) -> None:
        for round_ in (None, [], "secret-json", {"samples": None}, {"samples": [None]},
                       {"analysis": []}, {"analysis": {"results": {}}}):
            with self.subTest(round_=round_):
                result = parsed([scored_round(), round_], cancelled=True)
                self.assertIn("round 2 is malformed", result.error)
                self.assertNotIn("secret-json", result.error)
                self.assertEqual(result.rounds, ())
                self.assertTrue(result.cancelled)
                self.assertEqual(result.bank_models, 140)

    def test_empty_report_is_not_scored(self) -> None:
        result = parsed([])
        self.assertIsNone(result.latest_scored_round)
        self.assertEqual(result.scored_rounds, 0)
        self.assertEqual(result.confidence_status, "Not scored")


class BlockingProcess:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.terminated = threading.Event()
        self.returncode = None
        self.terminate_calls = 0

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.terminated.set()

    def communicate(self):
        self.entered.set()
        if not self.terminated.wait(2):
            raise RuntimeError("fake process was not terminated")
        self.returncode = 143
        return report([], cancelled=True), ""


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events: list[DetectionProgress] = []
        self.calls: list[str] = []

    def session(self, run_model=None, *, models=("m1", "m2"), emit=None, popen=subprocess.Popen, key="secret-key") -> FingerprintSession:
        if run_model is None:
            def run_model(model):
                self.calls.append(model)
                return replace(parsed(), model=model)
        return FingerprintSession(models, "https://endpoint.test/v1", key, CONFIG,
                                  emit or self.events.append, run_model=run_model, popen=popen)

    def assert_done(self, reason: str, completed: int, total: int = 2) -> None:
        done = [event for event in self.events if event.kind == "queue_done"]
        self.assertEqual(len(done), 1)
        self.assertEqual((done[0].reason, done[0].completed, done[0].total), (reason, completed, total))

    def test_sequential_model_order_and_progress(self) -> None:
        self.session().run()
        self.assertEqual(self.calls, ["m1", "m2"])
        self.assertEqual([event.kind for event in self.events], [
            "model_started", "model_finished", "model_started", "model_finished", "queue_done",
        ])
        self.assertEqual([(event.model, event.index, event.completed, event.rounds) for event in self.events[:-1]], [
            ("m1", 1, 0, 2), ("m1", 1, 1, 2), ("m2", 2, 1, 2), ("m2", 2, 2, 2),
        ])
        self.assert_done("completed", 2)

    def test_auth_stops_before_next_model(self) -> None:
        for status in (401, 403):
            with self.subTest(status=status):
                self.events.clear()
                self.calls.clear()
                def run_model(model):
                    self.calls.append(model)
                    return replace(parsed([{"samples": [{"error": f"HTTP {status}: denied"}]}]), model=model)
                self.session(run_model).run()
                self.assertEqual(self.calls, ["m1"])
                self.assert_done("auth", 1)

    def test_ordinary_failure_and_invalid_report_continue(self) -> None:
        for failure in (ModelDetection("m1", 2, error="network failed"),
                        parse_report("m1", "invalid", "Error: unavailable", 1, 2)):
            with self.subTest(failure=failure):
                self.events.clear()
                self.calls.clear()
                def run_model(model):
                    self.calls.append(model)
                    return failure if model == "m1" else replace(parsed(), model=model)
                self.session(run_model).run()
                self.assertEqual(self.calls, ["m1", "m2"])
                self.assert_done("completed", 2)

    def test_subprocess_oserror_is_per_model_failure_and_redacted(self) -> None:
        process = Mock(returncode=0)
        process.communicate.return_value = (report(), "")
        popen = Mock(side_effect=[OSError("could not launch secret-key"), process])
        session = FingerprintSession(["m1", "m2"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        failures = [event.result for event in self.events if event.kind == "model_finished"]
        self.assertIn("[REDACTED]", failures[0].error)
        self.assertNotIn("secret-key", repr(self.events))
        self.assertEqual(failures[1].scored_rounds, 1)
        self.assert_done("completed", 2)

    def test_popen_contract(self) -> None:
        process = Mock(returncode=0)
        process.communicate.return_value = (report(), "")
        popen = Mock(return_value=process)
        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        args, kwargs = popen.call_args
        self.assertEqual(args, (build_command(CONFIG),))
        self.assertEqual({name: value for name, value in kwargs.items() if name != "env"}, {
            "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            "text": True, "encoding": "utf-8",
        })
        self.assertEqual(kwargs["env"]["API_KEY"], "secret-key")
        self.assertEqual(kwargs["env"]["BASE_URL"], "url")
        self.assertEqual(kwargs["env"]["MODEL"], "m1")
        self.assert_done("completed", 1, 1)

    def test_communicate_oserror_terminates_process_and_continues(self) -> None:
        failed = Mock(returncode=None)
        failed.poll.return_value = None
        failed.communicate.side_effect = OSError("read failed secret-key")
        successful = Mock(returncode=0)
        successful.communicate.return_value = (report(), "")
        session = FingerprintSession(
            ["m1", "m2"], "url", "secret-key", CONFIG, self.events.append,
            popen=Mock(side_effect=[failed, successful]),
        )
        session.run()
        failed.terminate.assert_called_once()
        self.assertIn("read failed [REDACTED]", self.events[1].result.error)
        self.assertEqual(self.events[3].result.scored_rounds, 1)
        self.assert_done("completed", 2)

    def test_unexpected_failure_after_finished_model_keeps_completed_count(self) -> None:
        def run_model(model):
            self.calls.append(model)
            if model == "m2":
                raise RuntimeError("unexpected secret-key failure")
            return replace(parsed(), model=model)
        self.session(run_model).run()
        self.assertEqual(self.calls, ["m1", "m2"])
        self.assert_done("error", 1)
        self.assertEqual(self.events[-1].message, "unexpected [REDACTED] failure")

    def test_pre_stopped_session_does_not_run_model(self) -> None:
        session = self.session()
        session.stop()
        self.assertTrue(session.stopping)
        session.run()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [DetectionProgress("queue_done", total=2, reason="stopped")])

    def test_stop_during_started_event_does_not_spawn(self) -> None:
        def emit(event):
            self.events.append(event)
            if event.kind == "model_started":
                session.stop()
        session = self.session(emit=emit)
        session.run()
        self.assertEqual(self.calls, [])
        self.assertTrue(self.events[1].result.cancelled)
        self.assert_done("stopped", 1)

    def test_stop_between_models_and_at_final_finished_event(self) -> None:
        for models in (("m1", "m2"), ("m1",)):
            with self.subTest(models=models):
                self.events.clear()
                self.calls.clear()
                def emit(event):
                    self.events.append(event)
                    if event.kind == "model_finished":
                        session.stop()
                session = self.session(models=models, emit=emit)
                session.run()
                self.assertEqual(self.calls, ["m1"])
                self.assert_done("stopped", 1, len(models))

    def test_cancelled_result_stops_queue_without_stop_request(self) -> None:
        self.session(lambda model: ModelDetection(model, 2, cancelled=True)).run()
        self.assert_done("stopped", 1)

    def test_stop_takes_precedence_over_auth(self) -> None:
        def run_model(model):
            session.stop()
            return parsed([{"samples": [{"error": "HTTP 401: denied"}]}])
        session = self.session(run_model)
        session.run()
        self.assert_done("stopped", 1)

    def test_stop_after_completion_does_not_touch_cleared_process(self) -> None:
        process = Mock(returncode=0)
        process.communicate.return_value = (report(), "")
        session = FingerprintSession(["m1"], "url", "key", CONFIG, self.events.append, popen=Mock(return_value=process))
        session.run()
        session.stop()
        session.stop()
        process.terminate.assert_not_called()
        self.assert_done("completed", 1, 1)

    def test_blocking_process_is_terminated_and_session_stops(self) -> None:
        process = BlockingProcess()
        session = FingerprintSession(["m1", "m2"], "url", "key", CONFIG, self.events.append, popen=lambda *args, **kwargs: process)
        thread = threading.Thread(target=session.run, daemon=True)
        thread.start()
        try:
            self.assertTrue(process.entered.wait(1))
        finally:
            session.stop()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(process.terminate_calls, 1)
        self.assertTrue(self.events[1].result.cancelled)
        self.assert_done("stopped", 1)

    def test_stop_before_popen_assignment_terminates_new_process(self) -> None:
        process = BlockingProcess()
        def popen(*args, **kwargs):
            session.stop()
            return process
        session = FingerprintSession(["m1", "m2"], "url", "key", CONFIG, self.events.append, popen=popen)
        session.run()
        self.assertEqual(process.terminate_calls, 1)
        self.assert_done("stopped", 1)

    def test_termination_oserror_is_safe(self) -> None:
        for error in (OSError("already gone"), ProcessLookupError("already gone")):
            with self.subTest(error=error):
                self.events.clear()
                process = Mock(returncode=143)
                process.poll.return_value = None
                process.terminate.side_effect = error
                process.communicate.return_value = (report([], cancelled=True), "")
                def popen(*args, **kwargs):
                    session.stop()
                    return process
                session = FingerprintSession(["m1"], "url", "key", CONFIG, self.events.append, popen=popen)
                session.run()
                self.assert_done("stopped", 1, 1)

    def test_unexpected_exception_emits_one_redacted_error_outcome(self) -> None:
        def run_model(model):
            raise RuntimeError("unexpected secret-key failure")
        self.session(run_model).run()
        self.assert_done("error", 0)
        self.assertEqual(self.events[-1].message, "unexpected [REDACTED] failure")
        self.assertNotIn("secret-key", repr(self.events))

    def test_unexpected_communicate_error_terminates_process(self) -> None:
        process = Mock(returncode=None)
        process.poll.return_value = None
        process.communicate.side_effect = RuntimeError("unexpected secret-key failure")
        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=Mock(return_value=process))
        session.run()
        process.terminate.assert_called_once()
        self.assert_done("error", 0, 1)
        self.assertNotIn("secret-key", repr(self.events))
        session.stop()
        process.terminate.assert_called_once()

    def test_stderr_errors_are_redacted_after_parsing(self) -> None:
        process = Mock(returncode=1)
        process.communicate.return_value = ("invalid", "Error: key secret-key denied")
        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=Mock(return_value=process))
        session.run()
        self.assertEqual(self.events[1].result.error, "key [REDACTED] denied")
        self.assertNotIn("secret-key", repr(self.events))
        self.assert_done("completed", 1, 1)

    def test_report_strings_and_emitted_model_names_are_redacted(self) -> None:
        round_ = scored_round(label="secret-key label")
        round_["error"] = "secret-key round error"
        round_["samples"][0]["error"] = "HTTP 401: secret-key denied"
        round_["analysis"]["evidence"]["reason"] = "secret-key reason"
        round_["analysis"]["results"] = [{
            "model": "secret-key candidate", "display_name": "secret-key display",
            "family_name": "secret-key family", "score": 1, "probability": 0.5,
        }]
        result = replace(parsed([round_]), model="secret-key model", error="secret-key model error")
        self.session(lambda model: result, models=("secret-key selected",)).run()
        self.assertNotIn("secret-key", repr(self.events))
        self.assertIn("[REDACTED]", repr(self.events))
        self.assertTrue(self.events[1].result.auth_error)
        self.assert_done("auth", 1, 1)

    def test_missing_key_fails_preflight_without_starting_model(self) -> None:
        self.session(key="").run()
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.events), 1)
        self.assert_done("error", 0)
        self.assertEqual(
            self.events[-1].message,
            "Fingerprint detection requires an API key. Enter one or use a profile with a stored key.",
        )

    def test_empty_queue_completes(self) -> None:
        self.session(models=()).run()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [DetectionProgress("queue_done", reason="completed")])

    def test_start_uses_daemon_thread(self) -> None:
        done = threading.Event()
        daemon_flags = []
        def emit(event):
            self.events.append(event)
            if event.kind == "queue_done":
                daemon_flags.append(threading.current_thread().daemon)
                done.set()
        self.session(models=(), emit=emit).start()
        self.assertTrue(done.wait(1))
        self.assertEqual(daemon_flags, [True])


if __name__ == "__main__":
    unittest.main()
