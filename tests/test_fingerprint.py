from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from llm_model_tester import fingerprint
from llm_model_tester.fingerprint import (
    Candidate,
    DetectionConfig,
    DetectionProgress,
    DetectionRound,
    FingerprintSession,
    ModelDetection,
    RoundLeaderCount,
    build_command,
    build_env,
    detector_problem,
    parse_report,
)


CONFIG = DetectionConfig(rounds=2, timeout_s=120, stall_timeout_s=60)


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
        env = build_env("https://endpoint.test/v1", "secret-key", "selected-model", 60, {})
        report_path = Path("/tmp/report.json")
        command = build_command(CONFIG, report_path)
        self.assertEqual(command, [
            "node", "--require", str(fingerprint.FPD_STALL_GUARD), str(fingerprint.FPD_SCRIPT),
            "detect", "--api", "cc", "--count", "3", "--parallel", "1", "--repeat", "2",
            "--timeout", "120", "--no-update-check", "--output", str(report_path),
        ])
        self.assertNotIn("--json", command)
        self.assertNotIn("secret-key", command)
        self.assertNotIn(env["API_KEY"], command)
        self.assertNotIn(env["BASE_URL"], command)
        self.assertNotIn(env["MODEL"], command)
        self.assertEqual(
            fingerprint.FPD_SCRIPT,
            Path(fingerprint.__file__).resolve().parent.parent / "node_modules/lmfpd/bin/fpd.js",
        )
        self.assertEqual(
            fingerprint.FPD_STALL_GUARD,
            Path(fingerprint.__file__).resolve().parent / "fpd_stall_guard.cjs",
        )

    def test_responses_command(self) -> None:
        report_path = Path("/tmp/report.json")
        command = build_command(replace(CONFIG, protocol="openai-responses"), report_path)
        self.assertEqual(command, [
            "node", "--require", str(fingerprint.FPD_STALL_GUARD), str(fingerprint.FPD_SCRIPT),
            "detect", "--api", "responses", "--count", "3", "--parallel", "1", "--repeat", "2",
            "--timeout", "120", "--no-update-check", "--output", str(report_path),
        ])

    def test_environment_overrides_without_mutating_parent(self) -> None:
        parent = {
            "KEEP": "yes", "API_KEY": "parent-key", "BASE_URL": "parent-url",
            "MODEL": "parent-model", "FPD_STALL_TIMEOUT_MS": "1",
        }
        before = parent.copy()
        env = build_env("https://endpoint.test/v1", "secret-key", "selected-model", 60, parent)
        self.assertEqual(parent, before)
        self.assertEqual(env, {
            "KEEP": "yes", "API_KEY": "secret-key", "BASE_URL": "https://endpoint.test/v1",
            "MODEL": "selected-model", "FPD_STALL_TIMEOUT_MS": "60000",
        })
        self.assertIsNot(env, parent)

    def test_default_environment_is_copied(self) -> None:
        with patch.dict(os.environ, {"FP_TEST_KEEP": "kept", "API_KEY": "old-key"}):
            before = dict(os.environ)
            env = build_env("url", "new-key", "model", 60)
            self.assertEqual(dict(os.environ), before)
            self.assertEqual(env["FP_TEST_KEEP"], "kept")
            self.assertEqual(env["FPD_STALL_TIMEOUT_MS"], "60000")
            self.assertEqual(env["API_KEY"], "new-key")

    def test_empty_base_environment_does_not_inherit_parent(self) -> None:
        self.assertEqual(build_env("url", "key", "model", 60, {}), {
            "BASE_URL": "url", "API_KEY": "key", "MODEL": "model",
            "FPD_STALL_TIMEOUT_MS": "60000",
        })

    def test_missing_node_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value=None), patch.object(Path, "is_file") as is_file:
            self.assertEqual(detector_problem(), "Fingerprint detector requires Node.js 22+ on PATH.")
            is_file.assert_not_called()

    def test_missing_detector_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value="/usr/bin/node"), patch.object(Path, "is_file", return_value=False):
            self.assertEqual(
                detector_problem(),
                "Fingerprint detector is not installed. Reinstall LLM Model Tester, then try again.",
            )

    def test_missing_stall_guard_preflight(self) -> None:
        with patch.object(fingerprint.shutil, "which", return_value="/usr/bin/node"), \
                patch.object(Path, "is_file", side_effect=[True, False]):
            self.assertEqual(
                detector_problem(),
                "Fingerprint stall guard is missing. Restore llm_model_tester/fpd_stall_guard.cjs.",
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
        self.assertEqual(result.evidence_status, "Complete ranking")
        self.assertEqual(result.calibrated_probability, 0.75)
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

    def test_stall_property_matches_only_the_guard_error_prefix(self) -> None:
        stalled = parsed([{"samples": [{"error": "Response stalled: no new data for 60s (chunk stall limit)."}]}])
        ordinary = parsed([{"samples": [{"error": "connection timed out"}]}])
        self.assertTrue(stalled.stalled)
        self.assertFalse(ordinary.stalled)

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
        self.assertEqual(result.evidence_status, "Partial ranking")
        self.assertIsNone(result.calibrated_probability)
        self.assertEqual(result.rounds[0].used_outputs, 1)
        self.assertIsNone(result.rounds[0].candidates[0].probability)

    def test_uncalibrated_label_never_displays_probability(self) -> None:
        result = parsed([scored_round(label="Uncalibrated ranking")])
        self.assertEqual(result.evidence_status, "Uncalibrated ranking")
        self.assertIsNone(result.calibrated_probability)
        self.assertEqual(result.rounds[0].candidates[0].probability, 0.75)

    def test_calibrated_label_without_probability_is_uncalibrated(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [candidate(probability=None)]
        result = parsed([round_])
        self.assertEqual(result.evidence_status, "Uncalibrated ranking")
        self.assertIsNone(result.calibrated_probability)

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
                self.assertEqual(result.http_statuses, frozenset({status}))
                self.assertEqual(result.evidence_status, "No ranking")
                self.assertIsNone(result.calibrated_probability)

    def test_http_statuses_use_exact_prefixes_and_include_round_errors(self) -> None:
        result = parsed([
            {"samples": [{"error": "HTTP 401: denied"}, {"error": "Unexpected HTTP 403"}],
             "error": "HTTP 500"},
            {"samples": [], "error": "connection reset"},
        ])
        self.assertEqual(result.http_statuses, frozenset({401, 500}))
        self.assertEqual(result.error_texts,
                         ("HTTP 500", "HTTP 401: denied", "Unexpected HTTP 403", "connection reset"))

    def test_auth_sample_prefix_accepts_localized_colon_not_longer_status(self) -> None:
        for error, status in (("HTTP 401：denied", 401), ("HTTP 403：denied", 403),
                              ("HTTP 4010: denied", None), ("HTTP 403denied", None)):
            with self.subTest(error=error):
                result = parsed([{"samples": [{"error": error}]}])
                self.assertEqual(result.http_statuses, frozenset() if status is None else frozenset({status}))

    def test_cancelled_json_is_parsed_despite_exit_143(self) -> None:
        result = parse_report("model", report([], cancelled=True), "terminated", 143, 2)
        self.assertIsNone(result.error)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.evidence_status, "No ranking")
        self.assertIsNone(result.calibrated_probability)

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
        self.assertEqual(result.evidence_status, "Partial ranking")
        self.assertIsNone(result.calibrated_probability)
        self.assertEqual(replace(result, cancelled=True).evidence_status, "Partial ranking")

    def test_unscored_round_uses_explicit_unscored_contract(self) -> None:
        round_ = scored_round(label="Not like a language model reply")
        round_["analysis"]["results"] = []
        round_["analysis"]["used_outputs"] = 2
        result = parsed([round_])
        self.assertEqual(result.rounds[0].label, "Not scored")
        self.assertEqual(result.rounds[0].reason, "No ranking was produced.")
        self.assertEqual(result.rounds[0].used_outputs, 2)
        self.assertEqual(result.evidence_status, "No ranking")
        self.assertIsNone(result.calibrated_probability)

    def test_scored_not_model_evidence_status(self) -> None:
        for label in ("Not like a language model reply", "Not a model reply"):
            with self.subTest(label=label):
                result = parsed([scored_round(label=label)])
                self.assertEqual(result.evidence_status, "No identified reply")
                self.assertIsNone(result.calibrated_probability)
                self.assertEqual(result.rounds[0].candidates[0].probability, 0.75)

    def test_round_leaders_group_by_model_and_keep_first_display_name(self) -> None:
        first = scored_round(1)
        second = scored_round(2)
        second["analysis"]["results"][0]["display_name"] = "Bank-First Renamed"
        result = parsed([first, second])
        self.assertEqual(result.round_leader_counts, (
            RoundLeaderCount("bank-first", "Bank-First", (1, 2)),
        ))

    def test_round_leaders_keep_first_appearance_order_and_indices(self) -> None:
        second = scored_round(2)
        second["analysis"]["results"][0].update(model="bank-second", display_name="Bank-Second")
        result = parsed([scored_round(1), second, scored_round(3)])
        self.assertEqual(result.round_leader_counts, (
            RoundLeaderCount("bank-first", "Bank-First", (1, 3)),
            RoundLeaderCount("bank-second", "Bank-Second", (2,)),
        ))

    def test_round_leaders_include_partial_and_uncalibrated_and_exclude_non_identifying_rounds(self) -> None:
        no_candidates = scored_round(4)
        no_candidates["analysis"]["results"] = []
        unscored = {"index": 3, "samples": [], "analysis": {"results": []}}
        result = parsed([
            scored_round(1, "Partial ranking"),
            scored_round(2, "Uncalibrated ranking"),
            unscored,
            no_candidates,
            scored_round(5, "Not like a language model reply"),
            scored_round(6, "Not a model reply"),
        ])
        self.assertEqual(result.round_leader_counts, (
            RoundLeaderCount("bank-first", "Bank-First", (1, 2)),
        ))

    def test_round_leaders_empty_without_qualifying_rounds(self) -> None:
        result = parsed([
            {"index": 1, "samples": [], "analysis": {"results": []}},
            scored_round(2, "Not a model reply"),
        ])
        self.assertEqual(result.round_leader_counts, ())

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
        self.assertEqual(result.evidence_status, "Uncalibrated ranking")
        self.assertIsNone(result.calibrated_probability)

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
                result = parsed([round_])
                self.assertEqual(result.rounds[0].candidates, (Candidate("kept", "kept", "", 1.0, None),))
                self.assertEqual(result.evidence_status, "Uncalibrated ranking")
                self.assertIsNone(result.calibrated_probability)

    def test_probability_boundaries_are_retained(self) -> None:
        for probability in (0, 1):
            with self.subTest(probability=probability):
                round_ = scored_round()
                round_["analysis"]["results"] = [candidate(probability=probability)]
                result = parsed([round_])
                self.assertEqual(result.evidence_status, "Complete ranking")
                self.assertEqual(result.calibrated_probability, probability)

    def test_all_malformed_candidates_produce_unscored_round(self) -> None:
        round_ = scored_round()
        round_["analysis"]["results"] = [None, {}]
        result = parsed([round_])
        self.assertIsNone(result.error)
        self.assertEqual(result.rounds[0].candidates, ())
        self.assertEqual(result.rounds[0].label, "Not scored")
        self.assertEqual(result.evidence_status, "No ranking")
        self.assertIsNone(result.calibrated_probability)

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
                self.assertEqual(result.evidence_status, "No ranking")
                self.assertIsNone(result.calibrated_probability)

    def test_empty_report_is_not_scored(self) -> None:
        result = parsed([])
        self.assertIsNone(result.latest_scored_round)
        self.assertEqual(result.scored_rounds, 0)
        self.assertEqual(result.evidence_status, "No ranking")
        self.assertIsNone(result.calibrated_probability)

    def test_calibration_requires_exactly_three_valid_samples(self) -> None:
        for used_outputs, sample_count in ((0, 3), (1, 3), (2, 3), (4, 3), (3, 0), (3, 2), (3, 4), (2, 2), (4, 4)):
            with self.subTest(used_outputs=used_outputs, sample_count=sample_count):
                round_ = scored_round()
                round_["analysis"]["used_outputs"] = used_outputs
                round_["samples"] = [{} for _ in range(sample_count)]
                result = parsed([round_])
                self.assertEqual(result.evidence_status, "Uncalibrated ranking")
                self.assertIsNone(result.calibrated_probability)
                self.assertEqual(result.rounds[0].candidates[0].probability, 0.75)

    def test_partial_labels_never_expose_retained_probability(self) -> None:
        for label in ("Partial", "Partial ranking", "Partial sample ranking"):
            with self.subTest(label=label):
                result = parsed([scored_round(label=label)])
                self.assertEqual(result.evidence_status, "Partial ranking")
                self.assertIsNone(result.calibrated_probability)
                self.assertEqual(result.rounds[0].candidates[0].probability, 0.75)

    def test_unknown_scored_label_is_uncalibrated(self) -> None:
        result = parsed([scored_round(label="Future detector label")])
        self.assertEqual(result.evidence_status, "Uncalibrated ranking")
        self.assertIsNone(result.calibrated_probability)

    def test_probability_is_from_latest_scored_round_not_earlier_calibration(self) -> None:
        later = scored_round(2)
        later["analysis"]["results"] = [candidate(probability=None)]
        result = parsed([scored_round(), later])
        self.assertEqual(result.latest_scored_round.index, 2)
        self.assertEqual(result.evidence_status, "Uncalibrated ranking")
        self.assertIsNone(result.calibrated_probability)

    def test_complete_evidence_survives_later_failure_or_stop(self) -> None:
        result = parsed([scored_round(), {"samples": [{"error": "Timed out."}], "error": "No ranking."}])
        for execution in ({}, {"cancelled": True}, {"error": "Detector failed."}, {"cancelled": True, "error": "Detector failed."}):
            with self.subTest(execution=execution):
                retained = replace(result, **execution)
                self.assertEqual(retained.evidence_status, "Complete ranking")
                self.assertEqual(retained.calibrated_probability, 0.75)
                self.assertEqual(retained.scored_rounds, 1)

    def test_no_ranking_is_independent_of_execution_outcome(self) -> None:
        for execution in ({}, {"cancelled": True}, {"error": "Detector failed."}, {"cancelled": True, "error": "Detector failed."}):
            with self.subTest(execution=execution):
                result = replace(parsed([]), **execution)
                self.assertEqual(result.evidence_status, "No ranking")
                self.assertIsNone(result.calibrated_probability)

    def test_direct_nonfinite_or_out_of_range_probability_is_not_calibrated(self) -> None:
        result = parsed()
        round_ = result.rounds[0]
        for probability in (float("nan"), float("inf"), float("-inf"), -0.1, 1.1):
            with self.subTest(probability=probability):
                candidate_ = replace(round_.candidates[0], probability=probability)
                invalid = replace(result, rounds=(replace(round_, candidates=(candidate_,)),))
                self.assertEqual(invalid.evidence_status, "Uncalibrated ranking")
                self.assertIsNone(invalid.calibrated_probability)


class ProgressMessageTests(unittest.TestCase):
    def test_rewrites_round_prefix_and_uppercases_first_letter(self) -> None:
        self.assertEqual(
            fingerprint._progress_message("[2/3] leading: candidate\n"),
            "Round 2/3: Leading: candidate",
        )
        self.assertEqual(
            fingerprint._progress_message("[1/2] Sample 1: streaming (30/300)"),
            "Round 1/2: Sample 1: streaming (30/300)",
        )

    def test_blank_lines_are_ignored(self) -> None:
        for line in ("", "  \n", "\t"):
            with self.subTest(line=line):
                self.assertIsNone(fingerprint._progress_message(line))

    def test_non_round_lines_keep_their_text(self) -> None:
        self.assertEqual(fingerprint._progress_message("warning: slow"), "Warning: slow")
        self.assertEqual(fingerprint._progress_message("123 numbers"), "123 numbers")


class BlockingProcess:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.terminated = threading.Event()
        self.returncode = None
        self.terminate_calls = 0
        self.stdout = io.StringIO(report([], cancelled=True))
        self.stderr = io.StringIO()

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.terminated.set()

    def wait(self) -> int:
        self.entered.set()
        if not self.terminated.wait(2):
            raise RuntimeError("fake process was not terminated")
        self.returncode = 143
        return self.returncode


class CompletedProcess:
    def __init__(
        self, command: list[str], *, report_text: str | None = None,
        stderr_text: str = "", returncode: int = 0,
        stdout_pipe: object | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout_pipe if stdout_pipe is not None else io.StringIO()
        self.stderr = io.StringIO(stderr_text)
        self.terminate_calls = 0
        path = output_path(command)
        if report_text is not None and path is not None:
            path.write_text(report_text, encoding="utf-8")

    def wait(self) -> int:
        return self.returncode

    def poll(self) -> int:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1


def output_path(command: list[str]) -> Path | None:
    try:
        return Path(command[command.index("--output") + 1])
    except (ValueError, IndexError):
        return None


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events: list[DetectionProgress] = []
        self.calls: list[str] = []

    def session(self, run_model=None, *, models=("m1", "m2"), emit=None, key="secret-key") -> FingerprintSession:
        if run_model is None:
            def run_model(model):
                self.calls.append(model)
                return replace(parsed(), model=model)
        return FingerprintSession(models, "https://endpoint.test/v1", key, CONFIG,
                                  emit or self.events.append, run_model=run_model)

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
        self.assertEqual([(event.model, event.completed, event.rounds) for event in self.events[:-1]], [
            ("m1", 0, 2), ("m1", 1, 2), ("m2", 1, 2), ("m2", 2, 2),
        ])
        self.assert_done("completed", 2)

    def test_auth_errors_continue_to_next_model(self) -> None:
        for status in (401, 403):
            for all_denied, earlier_evidence in ((False, False), (True, False), (False, True)):
                with self.subTest(status=status, all_denied=all_denied, earlier_evidence=earlier_evidence):
                    self.events.clear()
                    self.calls.clear()
                    error = f"HTTP {status}: denied"
                    rounds = [scored_round(1)] if earlier_evidence else []
                    rounds.append({"index": 2 if earlier_evidence else 1, "samples": [{"error": error}]})
                    denied = parsed(rounds)

                    def run_model(model):
                        self.calls.append(model)
                        return replace(denied if model == "m1" or all_denied else parsed(), model=model)

                    self.session(run_model).run()
                    self.assertEqual(self.calls, ["m1", "m2"])
                    self.assertEqual([(event.kind, event.model, event.completed) for event in self.events[:-1]], [
                        ("model_started", "m1", 0), ("model_finished", "m1", 1),
                        ("model_started", "m2", 1), ("model_finished", "m2", 2),
                    ])
                    first, second = [event.result for event in self.events if event.kind == "model_finished"]
                    self.assertEqual(first, replace(denied, model="m1"))
                    self.assertEqual(first.error_texts, (error,))
                    self.assertEqual(first.http_statuses, frozenset({status}))
                    self.assertEqual(first.rounds[-1].sample_errors, ((1, error),))
                    self.assertEqual(first.scored_rounds, int(earlier_evidence))
                    if earlier_evidence:
                        self.assertEqual(first.latest_scored_round, parsed([scored_round(1)]).latest_scored_round)
                        self.assertEqual(first.evidence_status, "Complete ranking")
                        self.assertEqual(first.calibrated_probability, 0.75)
                    if all_denied:
                        self.assertEqual(second, replace(denied, model="m2"))
                        self.assertEqual(second.error_texts, (error,))
                        self.assertEqual(second.http_statuses, frozenset({status}))
                    else:
                        self.assertEqual(second, replace(parsed(), model="m2"))
                        self.assertEqual(second.error_texts, ())
                        self.assertEqual(second.scored_rounds, 1)
                    self.assert_done("completed", 2, 2)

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
        launched: list[bool] = []

        def popen(command, **_kwargs):
            if not launched:
                launched.append(True)
                raise OSError("could not launch secret-key")
            return CompletedProcess(command, report_text=report())

        session = FingerprintSession(["m1", "m2"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        failures = [event.result for event in self.events if event.kind == "model_finished"]
        self.assertIn("[REDACTED]", failures[0].error)
        self.assertNotIn("secret-key", repr(self.events))
        self.assertEqual(failures[1].scored_rounds, 1)
        self.assert_done("completed", 2)

    def test_popen_contract(self) -> None:
        calls: list[tuple[list[str], dict]] = []

        def popen(command, **kwargs):
            calls.append((command, kwargs))
            return CompletedProcess(command, report_text=report())

        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        command, kwargs = calls[0]
        self.assertEqual(command[:-2], build_command(CONFIG))
        self.assertEqual(command[-2], "--output")
        self.assertEqual(Path(command[-1]).name, "report.json")
        self.assertEqual({name: value for name, value in kwargs.items() if name != "env"}, {
            "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            "text": True, "encoding": "utf-8",
        })
        self.assertEqual(kwargs["env"]["API_KEY"], "secret-key")
        self.assertEqual(kwargs["env"]["BASE_URL"], "url")
        self.assertEqual(kwargs["env"]["MODEL"], "m1")
        self.assertEqual(kwargs["env"]["FPD_STALL_TIMEOUT_MS"], "60000")
        self.assert_done("completed", 1, 1)

    def test_stdout_read_oserror_does_not_stop_queue(self) -> None:
        class BrokenStdout:
            def read(self):
                raise OSError("read failed secret-key")

        calls: list[list[str]] = []

        def popen(command, **_kwargs):
            calls.append(command)
            if len(calls) == 1:
                return CompletedProcess(command, stdout_pipe=BrokenStdout(), returncode=1)
            return CompletedProcess(command, report_text=report())

        session = FingerprintSession(
            ["m1", "m2"], "url", "secret-key", CONFIG, self.events.append, popen=popen,
        )
        session.run()
        self.assertEqual(self.events[1].result.error, "Detector exited with status 1.")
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

    def test_stop_with_auth_error_stops_queue(self) -> None:
        for status in (401, 403):
            with self.subTest(status=status):
                self.events.clear()
                self.calls.clear()

                def run_model(model):
                    self.calls.append(model)
                    session.stop()
                    return replace(parsed([{"samples": [{"error": f"HTTP {status}: denied"}]}]), model=model)

                session = self.session(run_model)
                session.run()
                self.assertEqual(self.calls, ["m1"])
                self.assert_done("stopped", 1, 2)

    def test_stop_after_completion_does_not_touch_cleared_process(self) -> None:
        processes: list[CompletedProcess] = []

        def popen(command, **_kwargs):
            process = CompletedProcess(command, report_text=report())
            processes.append(process)
            return process

        session = FingerprintSession(["m1"], "url", "key", CONFIG, self.events.append, popen=popen)
        session.run()
        session.stop()
        session.stop()
        self.assertEqual(processes[0].terminate_calls, 0)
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

                def popen(command, **_kwargs):
                    session.stop()
                    process = CompletedProcess(
                        command, report_text=report([], cancelled=True), returncode=143,
                    )
                    process.poll = lambda: None

                    def terminate() -> None:
                        raise error

                    process.terminate = terminate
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

    def test_unexpected_stdout_error_terminates_process(self) -> None:
        class BrokenStdout:
            def read(self):
                raise RuntimeError("unexpected secret-key failure")

        processes: list[CompletedProcess] = []

        def popen(command, **_kwargs):
            process = CompletedProcess(command, stdout_pipe=BrokenStdout(), returncode=None)
            processes.append(process)
            return process

        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        self.assertEqual(processes[0].terminate_calls, 1)
        self.assert_done("error", 0, 1)
        self.assertNotIn("secret-key", repr(self.events))
        session.stop()
        self.assertEqual(processes[0].terminate_calls, 1)

    def test_stderr_errors_are_redacted_after_parsing(self) -> None:
        def popen(command, **_kwargs):
            return CompletedProcess(
                command, stderr_text="Error: key secret-key denied", returncode=1,
            )

        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, self.events.append, popen=popen)
        session.run()
        result = next(event.result for event in self.events if event.kind == "model_finished")
        self.assertEqual(result.error, "key [REDACTED] denied")
        self.assertNotIn("secret-key", repr(self.events))
        self.assert_done("completed", 1, 1)

    def test_broken_progress_sink_keeps_draining_stderr(self) -> None:
        def popen(command, **_kwargs):
            return CompletedProcess(
                command,
                stderr_text="[1/2] Sample 1: streaming\nError: key secret-key denied\n",
                returncode=1,
            )

        def emit(event: DetectionProgress) -> None:
            if event.kind == "model_progress":
                raise RuntimeError("ui sink gone")
            self.events.append(event)

        session = FingerprintSession(["m1"], "url", "secret-key", CONFIG, emit, popen=popen)
        session.run()
        result = next(event.result for event in self.events if event.kind == "model_finished")
        self.assertEqual(result.error, "key [REDACTED] denied")
        self.assertEqual([event.kind for event in self.events],
                         ["model_started", "model_finished", "queue_done"])
        self.assert_done("completed", 1, 1)

    def test_streamed_progress_and_output_report(self) -> None:
        payload = report()
        with tempfile.TemporaryDirectory() as root:
            script = Path(root) / "fake_detector.py"
            script.write_text(
                "import argparse, sys, time\n"
                "parser = argparse.ArgumentParser()\n"
                "parser.add_argument('--output')\n"
                "args, _ = parser.parse_known_args()\n"
                "sys.stderr.write('[1/2] Sample 1: streaming (30/300)\\n')\n"
                "sys.stderr.flush()\n"
                "time.sleep(0.05)\n"
                "sys.stderr.write('[1/2] Leading: candidate \\u00b7 75%\\n')\n"
                "sys.stderr.flush()\n"
                "time.sleep(0.05)\n"
                f"open(args.output, 'w', encoding='utf-8').write({payload!r})\n",
                encoding="utf-8",
            )

            def command(config, output_path=None):
                return [sys.executable, str(script), "--output", str(output_path)]

            with patch.object(fingerprint, "build_command", side_effect=command):
                session = FingerprintSession(
                    ["secret-key selected-model"], "https://endpoint.test/v1", "secret-key",
                    DetectionConfig(rounds=2, timeout_s=5, stall_timeout_s=60), self.events.append,
                    popen=subprocess.Popen,
                )
                session.run()

        messages = [event.message for event in self.events if event.kind == "model_progress"]
        self.assertEqual(messages, [
            "Round 1/2: Sample 1: streaming (30/300)",
            "Round 1/2: Leading: candidate \u00b7 75%",
        ])
        progress_models = {event.model for event in self.events if event.kind == "model_progress"}
        self.assertEqual(progress_models, {"[REDACTED] selected-model"})
        kinds = [event.kind for event in self.events]
        self.assertLess(kinds.index("model_progress"), kinds.index("model_finished"))
        result = next(event.result for event in self.events if event.kind == "model_finished")
        self.assertEqual(result.scored_rounds, 1)
        self.assertNotIn("secret-key", repr(self.events))
        self.assert_done("completed", 1, 1)

    def test_missing_output_file_uses_stderr_error(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            script = Path(root) / "failing_detector.py"
            script.write_text(
                "import sys\n"
                "sys.stderr.write('Error: key secret-key denied\\n')\n"
                "sys.stderr.flush()\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )

            def command(config, output_path=None):
                return [sys.executable, str(script)]

            with patch.object(fingerprint, "build_command", side_effect=command):
                session = FingerprintSession(
                    ["m1"], "url", "secret-key", DetectionConfig(rounds=1, timeout_s=5, stall_timeout_s=60),
                    self.events.append, popen=subprocess.Popen,
                )
                session.run()

        result = next(event.result for event in self.events if event.kind == "model_finished")
        self.assertEqual(result.error, "key [REDACTED] denied")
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
        self.assertEqual(self.events[1].result.http_statuses, frozenset({401}))
        self.assert_done("completed", 1, 1)

    def test_missing_key_fails_preflight_without_starting_model(self) -> None:
        self.session(key="").run()
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.events), 1)
        self.assert_done("error", 0)
        self.assertEqual(
            self.events[-1].message,
            "Fingerprint detection requires an API key. Enter one or use a connection with a stored key.",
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


class StallGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("node") is None:
            raise unittest.SkipTest("Node.js is unavailable")

    def run_node(self, source: str, stall_timeout_ms: str | None = "100") -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as root:
            script = Path(root) / "stall_guard_test.cjs"
            script.write_text(source, encoding="utf-8")
            env = os.environ.copy()
            if stall_timeout_ms is None:
                env.pop("FPD_STALL_TIMEOUT_MS", None)
            else:
                env["FPD_STALL_TIMEOUT_MS"] = stall_timeout_ms
            return subprocess.run(
                ["node", "--require", str(fingerprint.FPD_STALL_GUARD), str(script)],
                capture_output=True, text=True, timeout=10, env=env, check=False,
            )

    def test_chunks_within_limit_and_normal_eof(self) -> None:
        result = self.run_node("""
            const assert = require("node:assert/strict");
            const encoder = new TextEncoder();
            const stream = new ReadableStream({
              start(controller) {
                setTimeout(() => controller.enqueue(encoder.encode("a")), 0);
                setTimeout(() => controller.enqueue(encoder.encode("b")), 120);
                setTimeout(() => controller.enqueue(encoder.encode("c")), 240);
                setTimeout(() => controller.close(), 360);
              },
            });
            (async () => {
              const reader = stream.getReader();
              let text = "";
              let done = false;
              while (!done) {
                const result = await reader.read();
                done = result.done;
                if (!done) text += new TextDecoder().decode(result.value);
              }
              assert.equal(text, "abc");
              assert.equal(done, true);
              await reader.closed;
              reader.releaseLock();
              assert.equal(stream.locked, false);
            })().catch(error => { console.error(error); process.exitCode = 1; });
        """, "200")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_chunk_does_not_reset_stall_deadline(self) -> None:
        result = self.run_node("""
            const assert = require("node:assert/strict");
            const encoder = new TextEncoder();
            const timers = [];
            const stream = new ReadableStream({
              start(controller) {
                timers.push(setTimeout(() => controller.enqueue(encoder.encode("first")), 0));
                timers.push(setTimeout(() => controller.enqueue(new Uint8Array(0)), 200));
                timers.push(setTimeout(() => controller.enqueue(encoder.encode("late")), 400));
              },
              cancel() { timers.forEach(clearTimeout); },
            });
            (async () => {
              const reader = stream.getReader();
              await reader.read();
              const empty = await reader.read();
              assert.equal(empty.value.byteLength, 0);
              await assert.rejects(reader.read(), {
                message: "Response stalled: no new data for 0.3s (chunk stall limit).",
              });
            })().catch(error => { console.error(error); process.exitCode = 1; });
        """, "300")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stall_after_first_chunk_cancels_http_stream(self) -> None:
        result = self.run_node("""
            const assert = require("node:assert/strict");
            const http = require("node:http");
            const server = http.createServer((_request, response) => {
              response.writeHead(200);
              response.write("first");
            });
            server.listen(0, "127.0.0.1", async () => {
              try {
                const address = server.address();
                const response = await fetch(`http://127.0.0.1:${address.port}/`);
                const reader = response.body.getReader();
                const first = await reader.read();
                assert.equal(new TextDecoder().decode(first.value), "first");
                await assert.rejects(reader.read(), {
                  message: "Response stalled: no new data for 0.1s (chunk stall limit).",
                });
              } catch (error) {
                console.error(error);
                process.exitCode = 1;
              } finally {
                const closed = new Promise(resolve => server.close(resolve));
                server.closeAllConnections();
                await closed;
              }
            });
        """)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_first_chunk_is_not_bounded_by_guard(self) -> None:
        result = self.run_node("""
            const assert = require("node:assert/strict");
            const encoder = new TextEncoder();
            const stream = new ReadableStream({
              start(controller) {
                setTimeout(() => controller.enqueue(new Uint8Array(0)), 10);
                setTimeout(() => controller.enqueue(encoder.encode("a")), 250);
                setTimeout(() => controller.enqueue(encoder.encode("b")), 270);
                setTimeout(() => controller.close(), 290);
              },
            });
            (async () => {
              const reader = stream.getReader();
              assert.equal((await reader.read()).value.byteLength, 0);
              const first = await reader.read();
              const second = await reader.read();
              const end = await reader.read();
              assert.equal(new TextDecoder().decode(first.value), "a");
              assert.equal(new TextDecoder().decode(second.value), "b");
              assert.equal(end.done, true);
            })().catch(error => { console.error(error); process.exitCode = 1; });
        """)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cancel_forwarding_resolves_pending_read(self) -> None:
        result = self.run_node("""
            const assert = require("node:assert/strict");
            let cancelledWith;
            const stream = new ReadableStream({
              start(controller) { controller.enqueue(new Uint8Array([1])); },
              cancel(reason) { cancelledWith = reason; },
            });
            const reader = stream.getReader();
            (async () => {
              assert.deepEqual((await reader.read()).value, new Uint8Array([1]));
              const pending = reader.read();
              await reader.cancel("stopped");
              assert.deepEqual(await pending, { value: undefined, done: true });
              assert.equal(cancelledWith, "stopped");
              await reader.closed;
              reader.releaseLock();
              assert.equal(stream.locked, false);
            })().catch(error => { console.error(error); process.exitCode = 1; });
        """)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_preload_fails_closed_for_invalid_limits(self) -> None:
        for value, message in (
            (None, "Fingerprint chunk stall limit is missing or invalid."),
            ("", "Fingerprint chunk stall limit is missing or invalid."),
            ("bad", "Fingerprint chunk stall limit is missing or invalid."),
            ("0", "Fingerprint chunk stall limit is missing or invalid."),
            ("1.5", "Fingerprint chunk stall limit is missing or invalid."),
            ("-1", "Fingerprint chunk stall limit is missing or invalid."),
            ("9007199254740992", "Fingerprint chunk stall limit is too large."),
        ):
            with self.subTest(value=value):
                result = self.run_node("process.stdout.write('preload completed');", value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
