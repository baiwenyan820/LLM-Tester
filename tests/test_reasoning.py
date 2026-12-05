from __future__ import annotations

import hashlib
import json
import threading
import unittest
from collections.abc import Callable, Mapping
from dataclasses import replace
from unittest.mock import patch

import httpx

from llm_model_tester.api import CHAT_COMPLETIONS, RESPONSES, DiscoveredModel, StreamResult
from llm_model_tester.reasoning import (
    POSITIVE_EFFORTS,
    PROMPTS,
    PROMPT_SUITE,
    REJECTION_SKIP_REASON,
    ReasoningAttempt,
    ReasoningConfig,
    ReasoningDeclaration,
    ReasoningEligibility,
    ReasoningProgress,
    ReasoningTarget,
    classify_reasoning_result,
    endpoint_scope,
    lookup_reasoning_declaration,
    matching_reasoning_preset,
    reasoning_preset_controls,
    reasoning_presets,
    resolve_reasoning_target,
    run_reasoning_queue,
    summarize_reasoning,
    validate_reasoning_controls,
)


def encoded(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def discovered(claim: dict[str, object] | None = None, *, model: str = "model-a") -> DiscoveredModel:
    return DiscoveredModel(model, () if claim is None else (encoded(claim),))


def declaration(*, source_note: str = "Provider documentation", protocol: str = CHAT_COMPLETIONS) -> ReasoningDeclaration:
    off, on = reasoning_preset_controls("Reasoning effort", protocol=protocol)
    return ReasoningDeclaration("profile-a", endpoint_scope("https://example.test/v1"), protocol, "model-a", source_note, off, on)


def response(**changes: object) -> StreamResult:
    base = StreamResult(
        status="ok", first_byte_ms=1.0, ttft_ms=2.0, total_ms=3.0,
        tokens=1, tps=1.0, decode_tps=1.0, gaps_ms=[], gap_p50_ms=None,
        gap_p95_ms=None, gap_max_ms=None, content="42", reasoning="",
        finish_reason="stop", http_status=200, error=None,
        reasoning_tokens=0, stream_complete=True,
    )
    return replace(base, **changes)


def target(model: str = "model-a") -> ReasoningTarget:
    eligibility = resolve_reasoning_target(discovered({"supported_efforts": ["none", "high"]}, model=model), None, protocol=CHAT_COMPLETIONS)
    assert eligibility.target is not None
    return eligibility.target


class ControlValidationTests(unittest.TestCase):
    def test_every_allowed_pair_and_protocol(self) -> None:
        pairs = [
            ({"reasoning_effort": "none"}, {"reasoning_effort": "minimal"}, False),
            ({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "low"}}, True),
            ({"reasoning": {"enabled": False}}, {"reasoning": {"enabled": True}}, True),
            ({"reasoning": {"enabled": False}}, {"reasoning": {"enabled": True, "effort": "max"}}, True),
            ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}, False),
            ({"enable_thinking": False}, {"enable_thinking": True}, False),
            ({"chat_template_kwargs": {"enable_thinking": False}}, {"chat_template_kwargs": {"enable_thinking": True}}, False),
            ({"chat_template_kwargs": {"thinking": False}}, {"chat_template_kwargs": {"thinking": True}}, False),
        ]
        for off, on, both_protocols in pairs:
            for protocol in (CHAT_COMPLETIONS, RESPONSES):
                with self.subTest(off=off, on=on, protocol=protocol):
                    if protocol == RESPONSES and not both_protocols:
                        with self.assertRaisesRegex(ValueError, "Chat Completions"):
                            validate_reasoning_controls(encoded(off), encoded(on), protocol=protocol)
                    else:
                        actual = validate_reasoning_controls(json.dumps(off, indent=2), json.dumps(on, indent=2), protocol=protocol)
                        self.assertEqual(actual, (encoded(off), encoded(on)))
        for effort in POSITIVE_EFFORTS:
            for protocol in (CHAT_COMPLETIONS, RESPONSES):
                self.assertEqual(
                    json.loads(validate_reasoning_controls('{"reasoning":{"effort":"none"}}', encoded({"reasoning": {"effort": effort}}), protocol=protocol)[1]),
                    {"reasoning": {"effort": effort}},
                )

    def test_rejects_unsafe_or_ambiguous_controls(self) -> None:
        valid_off, valid_on = reasoning_preset_controls("Reasoning effort", protocol=CHAT_COMPLETIONS)
        invalid = [
            "", "{}", "[]", "null", "false", "42", "{", '{"reasoning":{"effort":"low"}}',
            '{"reasoning":{"effort":"minimal"}}', '{"reasoning":{"exclude":true}}',
            '{"reasoning":{"enabled":false,"effort":"none"}}',
            '{"reasoning":{"effort":"none","budget_tokens":1024}}',
            '{"reasoning":{"effort":"none","hide":true}}',
            '{"reasoning":{"effort":"none","effort":"none"}}',
            '{"reasoning":{"effort":"none"},"reasoning":{"effort":"none"}}',
            '{"reasoning":{"enabled":NaN}}', '{"reasoning":{"enabled":Infinity}}',
            '{"reasoning":{"enabled":-Infinity}}', '{"reasoning":{"enabled":0}}',
            '{"enable_thinking":0}', '{"chat_template_kwargs":{"thinking":0}}',
            '{"reasoning":{"effort":"off"}}',
            '{"thinking":{"type":"disabled","budget_tokens":1}}',
            '{"chat_template_kwargs":{"enable_thinking":false,"thinking":false}}',
        ]
        for field in ("model", "messages", "input", "stream", "max_tokens", "max_completion_tokens", "max_output_tokens", "stream_options", "api_key", "headers", "authorization", "temperature"):
            invalid.append(encoded({field: False}))
            invalid.append(encoded({"reasoning": {"effort": "none"}, field: False}))
        for off in invalid:
            with self.subTest(off=off), self.assertRaisesRegex(ValueError, "Off controls"):
                validate_reasoning_controls(off, valid_on, protocol=CHAT_COMPLETIONS)
        invalid_on = [
            '{"reasoning":{"effort":"none"}}', '{"reasoning":{"effort":"unknown"}}',
            '{"reasoning":{"enabled":1}}', '{"reasoning":{"enabled":true,"exclude":false}}',
            '{"reasoning":{"enabled":true,"effort":"none"}}',
            '{"enable_thinking":true}', '{"reasoning":{"enabled":true}}',
            '{"reasoning":{"effort":["high"]}}',
        ]
        for on in invalid_on:
            with self.subTest(on=on), self.assertRaisesRegex(ValueError, "On controls"):
                validate_reasoning_controls(valid_off, on, protocol=CHAT_COMPLETIONS)
        with self.assertRaisesRegex(ValueError, "toggle key"):
            validate_reasoning_controls('{"chat_template_kwargs":{"thinking":false}}', '{"chat_template_kwargs":{"enable_thinking":true}}', protocol=CHAT_COMPLETIONS)
        with self.assertRaisesRegex(ValueError, "Protocol"):
            validate_reasoning_controls(valid_off, valid_on, protocol="other")

    def test_presets_are_exact_valid_controls(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for preset in reasoning_presets(protocol):
                if preset == "Advanced JSON":
                    continue
                for effort in POSITIVE_EFFORTS:
                    with self.subTest(protocol=protocol, preset=preset, effort=effort):
                        off, on = reasoning_preset_controls(preset, protocol=protocol, effort=effort)
                        self.assertEqual(validate_reasoning_controls(off, on, protocol=protocol), (off, on))
                        matching = matching_reasoning_preset(off, on, protocol=protocol)
                        self.assertNotEqual(matching, "Advanced JSON")
                        self.assertEqual(reasoning_preset_controls(matching, protocol=protocol, effort=effort), (off, on))
        self.assertNotIn("Thinking type", reasoning_presets(RESPONSES))
        self.assertNotIn("Template thinking", reasoning_presets(RESPONSES))
        self.assertEqual(json.loads(reasoning_preset_controls("OpenAI effort", protocol=CHAT_COMPLETIONS)[0]), {"reasoning_effort": "none"})
        self.assertEqual(json.loads(reasoning_preset_controls("OpenAI effort", protocol=RESPONSES)[0]), {"reasoning": {"effort": "none"}})
        self.assertEqual(matching_reasoning_preset('{"enable_thinking":false}', '{"enable_thinking":true}', protocol=CHAT_COMPLETIONS), "Advanced JSON")
        self.assertEqual(matching_reasoning_preset("bad", "bad", protocol=CHAT_COMPLETIONS), "Advanced JSON")
        for preset, protocol, effort in (("Thinking type", RESPONSES, "high"), ("Advanced JSON", CHAT_COMPLETIONS, "high"), ("Reasoning effort", CHAT_COMPLETIONS, "none")):
            with self.subTest(preset=preset, effort=effort), self.assertRaises(ValueError):
                reasoning_preset_controls(preset, protocol=protocol, effort=effort)


class EligibilityTests(unittest.TestCase):
    def resolve(self, claim: dict[str, object] | None, saved: ReasoningDeclaration | None = None) -> ReasoningEligibility:
        return resolve_reasoning_target(discovered(claim), saved, protocol=CHAT_COMPLETIONS)

    def test_only_explicit_off_claims_qualify(self) -> None:
        for claim in (None, {}, {"supported_efforts": ["low", "minimal"]}, {"default_enabled": False}, {"supported_efforts": None}, {"supported_efforts": ["high"]}):
            with self.subTest(claim=claim):
                actual = self.resolve(claim)
                self.assertEqual((actual.status, actual.reason, actual.target), ("ineligible", "No advertised off capability", None))
        for claim in ({"supported_efforts": ["none", "high"]}, {"mandatory": False}):
            with self.subTest(claim=claim):
                actual = self.resolve(claim)
                self.assertEqual((actual.status, actual.reason), ("eligible", "Advertised off capability"))
                assert actual.target is not None
                self.assertEqual(actual.target.claim_source, "Endpoint metadata")
                self.assertEqual(json.loads(actual.target.claim_json), {"metadata": claim})
        for model in ("reasoning-ultra", "o3", "thinking-model"):
            self.assertEqual(resolve_reasoning_target(DiscoveredModel(model), None, protocol=CHAT_COMPLETIONS).status, "ineligible")

    def test_defaults_choose_high_then_highest_known_positive(self) -> None:
        for ladder, effort in ((["none", "max", "high"], "high"), (["none", "low", "xhigh"], "xhigh"), (["none", "minimal"], "minimal")):
            with self.subTest(ladder=ladder):
                actual = self.resolve({"supported_efforts": ladder})
                assert actual.target is not None
                self.assertEqual(json.loads(actual.target.off_json), {"reasoning": {"effort": "none"}})
                self.assertEqual(json.loads(actual.target.on_json), {"reasoning": {"effort": effort}})
        for claim, on in (({"mandatory": False}, {"enabled": True}), ({"supported_efforts": ["none"]}, {"enabled": True}), ({"mandatory": False, "supported_efforts": ["low", "high"]}, {"enabled": True, "effort": "high"})):
            with self.subTest(claim=claim):
                actual = self.resolve(claim)
                assert actual.target is not None
                self.assertEqual(json.loads(actual.target.off_json), {"reasoning": {"enabled": False}})
                self.assertEqual(json.loads(actual.target.on_json), {"reasoning": on})

    def test_sourced_declaration_is_claim_not_verified_documentation(self) -> None:
        saved = declaration(source_note="  Human says https://docs.invalid/reasoning  ")
        for claim, source in ((None, "Sourced declaration"), ({"mandatory": False}, "Endpoint metadata + sourced declaration")):
            with self.subTest(claim=claim):
                actual = self.resolve(claim, saved)
                assert actual.target is not None
                self.assertEqual(actual.target.claim_source, source)
                self.assertEqual(json.loads(actual.target.claim_json)["source_note"], saved.source_note)
                self.assertEqual((actual.target.off_json, actual.target.on_json), (saved.off_json, saved.on_json))
        self.assertEqual(self.resolve(None, declaration(source_note=" \n")).status, "ineligible")
        self.assertEqual(self.resolve({"mandatory": False}, declaration(source_note="")).status, "eligible")

    def test_mandatory_conflict_and_malformed_precedence(self) -> None:
        for claim in ({"mandatory": True}, {"mandatory": True, "invalid": True}, {"mandatory": True, "supported_efforts": 123}):
            with self.subTest(claim=claim):
                actual = self.resolve(claim)
                self.assertEqual((actual.status, actual.reason), ("ineligible", "Reasoning is advertised as mandatory"))
                sourced = self.resolve(claim, declaration())
                self.assertEqual((sourced.status, sourced.reason), ("conflict", "Conflicting claims"))
        self.assertEqual(self.resolve({"mandatory": True, "supported_efforts": ["none", "high"]}).status, "conflict")
        for claim in ({"invalid": True}, {"mandatory": "false"}, {"supported_efforts": False}, {"supported_efforts": ["none", 1]}, {"mandatory": False, "default_enabled": 0}, {"mandatory": False, "default_effort": None}):
            with self.subTest(claim=claim):
                actual = self.resolve(claim, declaration())
                self.assertEqual((actual.status, actual.reason, actual.target), ("invalid", "Invalid capability metadata", None))
        raw = encoded({"mandatory": False})
        self.assertEqual(resolve_reasoning_target(DiscoveredModel("model-a", (raw, raw)), None, protocol=CHAT_COMPLETIONS).status, "eligible")
        conflicts = DiscoveredModel("model-a", (raw, encoded({"mandatory": True, "invalid": True})))
        self.assertEqual(resolve_reasoning_target(conflicts, declaration(), protocol=CHAT_COMPLETIONS).status, "conflict")
        self.assertEqual(resolve_reasoning_target(DiscoveredModel("model-a", ("not JSON",)), declaration(), protocol=CHAT_COMPLETIONS).status, "invalid")

    def test_saved_controls_never_fall_back_or_override_claims(self) -> None:
        for claim in (None, {"mandatory": False}):
            with self.subTest(claim=claim):
                actual = self.resolve(claim, replace(declaration(), off_json='{"reasoning":{"effort":"low"}}'))
                self.assertEqual((actual.status, actual.reason), ("invalid", "Invalid reasoning controls"))
        actual = self.resolve({"supported_efforts": ["none", "low"]}, declaration())
        self.assertEqual((actual.status, actual.reason), ("conflict", "Conflicting claims"))
        actual = self.resolve({"mandatory": False, "supported_efforts": ["high"]}, declaration())
        self.assertEqual(actual.status, "conflict")
        off, on = reasoning_preset_controls("OpenAI effort", protocol=CHAT_COMPLETIONS)
        saved = replace(declaration(protocol=RESPONSES), off_json=off, on_json=on)
        actual = resolve_reasoning_target(discovered({"mandatory": False}), saved, protocol=RESPONSES)
        self.assertEqual((actual.status, actual.reason), ("invalid", "Invalid reasoning controls"))
        self.assertEqual(self.resolve({"mandatory": True}, replace(declaration(), off_json="bad")).status, "conflict")

    def test_exact_scoped_lookup_and_duplicates(self) -> None:
        saved = declaration()
        scope = dict(profile_id=saved.profile_id, endpoint_scope=saved.endpoint_scope, protocol=saved.protocol, model=saved.model)
        self.assertEqual(lookup_reasoning_declaration([saved, saved], **scope), saved)
        conflict = lookup_reasoning_declaration([saved, replace(saved, source_note="Other claim")], **scope)
        self.assertEqual(conflict, ReasoningEligibility("conflict", "Conflicting claims"))
        for key in scope:
            with self.subTest(key=key):
                changed = {**scope, key: "other"}
                self.assertIsNone(lookup_reasoning_declaration([saved], **changed))
        self.assertEqual(endpoint_scope(" https://example.test/v1/// "), hashlib.sha256(b"https://example.test/v1").hexdigest())
        self.assertNotEqual(endpoint_scope("https://EXAMPLE.test/v1"), saved.endpoint_scope)
        self.assertNotEqual(endpoint_scope("https://example.test/v2"), saved.endpoint_scope)


class SummaryTests(unittest.TestCase):
    def slots(self, off: StreamResult | None = None, on: StreamResult | None = None) -> list[ReasoningAttempt]:
        return [ReasoningAttempt("model-a", index, mode, off if mode == "off" and off is not None else on if mode == "on" and on is not None else response()) for index in (1, 2, 3) for mode in ("off", "on")]

    def test_two_direction_findings(self) -> None:
        cases = [
            (response(), response(), "Off observed", "Enabled reasoning not observed"),
            (response(), response(reasoning_tokens=8), "Off observed", "Reasoning observed"),
            (response(reasoning="thinking"), response(), "Reasoning observed despite off", "Enabled reasoning not observed"),
            (response(reasoning_tokens=None), response(reasoning_tokens=None), "Inconclusive", "Inconclusive"),
            (response(reasoning_signals=("reasoning.encrypted",)), response(reasoning_signals=("reasoning.summary",)), "Reasoning observed despite off", "Reasoning observed"),
        ]
        for off, on, off_status, on_status in cases:
            with self.subTest(off_status=off_status, on_status=on_status):
                summary = summarize_reasoning(self.slots(off, on), ["model-a"])[0]
                self.assertEqual((summary.off_status, summary.on_status, summary.attempted, summary.resolved), (off_status, on_status, 6, 6))

    def test_one_unknown_slot_prevents_negative_conclusion(self) -> None:
        variants = [
            response(reasoning_tokens=None), response(reasoning_tokens=True), response(reasoning_tokens=-1),
            response(reasoning_tokens=0.0), response(refused=True), response(finish_reason="content_filter"),
            response(finish_reason="length"), response(stream_complete=False), response(content=" \n"),
            response(status="error", error="transport"), response(status="cancelled"),
            response(status="timeout"), response(http_status=500), response(finish_reason=None),
        ]
        for variant in variants:
            for mode in ("off", "on"):
                with self.subTest(variant=variant, mode=mode):
                    slots = self.slots()
                    index = 0 if mode == "off" else 1
                    slots[index] = replace(slots[index], result=variant)
                    summary = summarize_reasoning(slots, ["model-a"])[0]
                    self.assertEqual(summary.off_status if mode == "off" else summary.on_status, "Inconclusive")
        self.assertEqual(summarize_reasoning(self.slots()[:-2], ["model-a"])[0].off_status, "Inconclusive")

    def test_positive_evidence_survives_incomplete_and_later_failure(self) -> None:
        for evidence in ({"reasoning_tokens": 1}, {"reasoning": " separate reasoning "}, {"reasoning_signals": ("reasoning.signature",)}):
            for terminal in ({"finish_reason": "length"}, {"status": "timeout", "stream_complete": False}, {"status": "cancelled", "stream_complete": False}, {"refused": True}):
                with self.subTest(evidence=evidence, terminal=terminal):
                    positive = response(**evidence, **terminal)
                    slots = [ReasoningAttempt("model-a", 1, "off", positive), ReasoningAttempt("model-a", 2, "off", response(status="error", http_status=500)), ReasoningAttempt("model-a", 1, "on", positive)]
                    summary = summarize_reasoning(slots, ["model-a"])[0]
                    self.assertEqual(summary.off_status, "Reasoning observed despite off")
                    self.assertEqual(summary.on_status, "Reasoning observed")
                    self.assertEqual(classify_reasoning_result(replace(positive, http_status=500)), "unknown")

    def test_rejection_precedence_and_resolved_counts(self) -> None:
        rejected = response(status="http_error", http_status=422)
        slots = [ReasoningAttempt("model-a", 1, "off", rejected)] + [ReasoningAttempt("model-a", index, "off", skip_reason=REJECTION_SKIP_REASON) for index in (2, 3)]
        slots += [ReasoningAttempt("model-a", 1, "on", response(reasoning_tokens=4)), ReasoningAttempt("model-a", 2, "on", rejected)]
        summary, empty = summarize_reasoning(slots, ["model-a", "model-b"])
        self.assertEqual((summary.off_status, summary.on_status, summary.attempted, summary.resolved), ("Advertised request rejected", "Reasoning observed", 3, 5))
        self.assertEqual((empty.off_status, empty.on_status, empty.attempted, empty.resolved), ("Inconclusive", "Inconclusive", 0, 0))
        self.assertEqual(summarize_reasoning([ReasoningAttempt("model-a", 1, "off", skip_reason="arbitrary")], ["model-a"])[0].resolved, 0)


class QueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = httpx.Client(trust_env=False)
        self.addCleanup(self.client.close)
        self.stop = threading.Event()
        self.events: list[ReasoningProgress] = []
        self.calls: list[tuple[str, int, str]] = []
        self.config = ReasoningConfig()
        self.respond: Callable[[str, int, str], StreamResult] = lambda model, index, mode: response()

    def measure(
        self, client: httpx.Client, *, base_url: str, api_key: str, model: str,
        protocol: str, prompt: str, max_tokens: int, request_usage: bool,
        stall_timeout_s: float, max_duration_s: float, should_stop: Callable[[], bool],
        reasoning_fields: Mapping[str, object] | None = None,
    ) -> StreamResult:
        self.assertIs(client, self.client)
        self.assertEqual((base_url, api_key), ("https://example.test/v1", "active-key"))
        self.assertEqual(protocol, self.config.protocol)
        self.assertEqual((max_tokens, request_usage), (self.config.max_tokens, True))
        self.assertEqual((stall_timeout_s, max_duration_s), (self.config.timeout_s, self.config.timeout_s))
        self.assertFalse(should_stop())
        index = PROMPTS.index(prompt) + 1
        mode = "off" if reasoning_fields == json.loads(target(model).off_json) else "on"
        self.assertEqual(reasoning_fields, json.loads(target(model).off_json if mode == "off" else target(model).on_json))
        self.calls.append((model, index, mode))
        return self.respond(model, index, mode)

    def queue(self, targets: list[ReasoningTarget] | None = None, emit: Callable[[ReasoningProgress], None] | None = None) -> None:
        with patch("llm_model_tester.reasoning.measure_stream", side_effect=self.measure):
            run_reasoning_queue(self.client, [target()] if targets is None else targets, base_url="https://example.test/v1", api_key="active-key", config=self.config, emit=self.events.append if emit is None else emit, stop=self.stop)

    def attempts(self) -> list[ReasoningAttempt]:
        return [event.attempt for event in self.events if event.attempt is not None]

    def test_fixed_suite_and_model_major_paired_order(self) -> None:
        self.assertEqual(PROMPT_SUITE, "reasoning-controls-v1")
        self.assertEqual(PROMPTS, (
            "Compute 739 * 863 + 587 * 419 - 268 * 347. Return only the integer.",
            "Five people A, B, C, D, and E occupy seats 1 through 5, one per seat. A is left of C. B is immediately right of D. E is not in an end seat. C is in seat 5. D is not in seat 1. List every valid left-to-right ordering, one per line, and nothing else.",
            "Find the minimum-cost path from S to T in this directed graph: S->A costs 4; S->B costs 2; B->A costs 1; A->C costs 5; B->C costs 8; B->D costs 10; C->D costs 2; D->T costs 3; C->T costs 6; A->T costs 15. Return only the total cost and the path.",
        ))
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            with self.subTest(protocol=protocol):
                self.events.clear()
                self.calls.clear()
                self.config = ReasoningConfig(123, 23.0, protocol)
                self.queue([target("model-a"), target("model-b")])
                expected = [(model, index, mode) for model in ("model-a", "model-b") for index in (1, 2, 3) for mode in ("off", "on")]
                self.assertEqual(self.calls, expected)
                self.assertEqual([event.completed for event in self.events if event.kind == "probe_finished"], list(range(1, 13)))
                self.assertEqual([event.completed for event in self.events if event.kind == "probe_started"], list(range(12)))
                self.assertEqual([event.model for event in self.events if event.kind == "model_started"], ["model-a", "model-b"])
                self.assertTrue(all(event.total == 12 for event in self.events))
                self.assertEqual((self.events[-1].kind, self.events[-1].reason, self.events[-1].completed), ("queue_done", "completed", 12))
                self.assertEqual([event.completed for event in self.events], sorted(event.completed for event in self.events))

    def test_invalid_target_anywhere_blocks_all_traffic(self) -> None:
        unsafe = replace(target("model-b"), on_json='{"model":"other"}')
        with self.assertRaisesRegex(ValueError, "On controls"):
            self.queue([target(), unsafe])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [])

    def test_only_eligible_resolved_models_enter_queue(self) -> None:
        offerings = [discovered(), discovered({"supported_efforts": ["low"]}), discovered({"mandatory": True}), DiscoveredModel("conflict", (encoded({"mandatory": False}), encoded({"mandatory": True})))]
        targets = [result.target for model in offerings if (result := resolve_reasoning_target(model, None, protocol=CHAT_COMPLETIONS)).target is not None]
        self.queue(targets)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [ReasoningProgress("queue_done", reason="completed")])

    def test_direction_rejection_skips_only_that_direction(self) -> None:
        for code in (400, 422):
            for rejected_mode in ("off", "on"):
                with self.subTest(code=code, mode=rejected_mode):
                    self.calls.clear()
                    self.events.clear()
                    self.respond = lambda model, index, mode: response(status="http_error", http_status=code) if mode == rejected_mode else response()
                    self.queue()
                    self.assertEqual(self.calls, [("model-a", index, mode) for index in (1, 2, 3) for mode in ("off", "on") if mode != rejected_mode or index == 1])
                    attempts = self.attempts()
                    self.assertEqual(len(attempts), 6)
                    self.assertEqual([attempt.prompt_index for attempt in attempts if attempt.skip_reason], [2, 3])
                    self.assertTrue(all(attempt.result is None and attempt.skip_reason == REJECTION_SKIP_REASON for attempt in attempts if attempt.skip_reason))
                    summary = summarize_reasoning(attempts, ["model-a"])[0]
                    self.assertEqual((summary.attempted, summary.resolved), (4, 6))
                    self.assertEqual(summary.off_status, "Advertised request rejected" if rejected_mode == "off" else "Off observed")
                    self.assertEqual(summary.on_status, "Advertised request rejected" if rejected_mode == "on" else "Enabled reasoning not observed")
                    self.assertEqual((self.events[-1].completed, self.events[-1].reason), (6, "completed"))

    def test_auth_stops_queue_retaining_response(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code):
                self.calls.clear()
                self.events.clear()
                self.respond = lambda model, index, mode: response(status="http_error", http_status=code)
                self.queue([target(), target("model-b")])
                self.assertEqual(self.calls, [("model-a", 1, "off")])
                self.assertEqual(self.attempts()[0].result.http_status, code)
                self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (1, 12, "auth"))

    def test_stop_before_first_between_modes_and_at_dispatch(self) -> None:
        self.stop.set()
        self.queue()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [ReasoningProgress("queue_done", total=6, reason="stopped")])
        self.stop.clear()
        self.events.clear()

        def emit(event: ReasoningProgress) -> None:
            self.events.append(event)
            if event.kind == "probe_finished":
                self.stop.set()

        self.queue(emit=emit)
        self.assertEqual(self.calls, [("model-a", 1, "off")])
        self.assertEqual((self.events[-1].completed, self.events[-1].reason), (1, "stopped"))
        self.stop.clear()
        self.events.clear()
        self.calls.clear()

        def stop_at_dispatch(event: ReasoningProgress) -> None:
            self.events.append(event)
            if event.kind == "probe_started":
                self.stop.set()

        self.queue(emit=stop_at_dispatch)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.events[-1].completed, self.events[-1].reason), (0, "stopped"))

    def test_cancelled_result_retains_partial_positive_evidence(self) -> None:
        partial = response(status="cancelled", reasoning_tokens=7, stream_complete=False)
        self.respond = lambda model, index, mode: partial
        self.queue()
        self.assertIs(self.attempts()[0].result, partial)
        self.assertEqual((self.events[-1].completed, self.events[-1].reason), (1, "stopped"))
        summary = summarize_reasoning(self.attempts(), ["model-a"])[0]
        self.assertEqual((summary.off_status, summary.on_status), ("Reasoning observed despite off", "Inconclusive"))

    def test_ordinary_failures_continue_without_retry(self) -> None:
        responses = [response(status="timeout", stream_complete=False), response(status="http_error", http_status=429), response(status="http_error", http_status=500), response(status="error", http_status=None), response(), response()]
        self.respond = lambda model, index, mode: responses[len(self.calls) - 1]
        self.queue()
        self.assertEqual(self.calls, [("model-a", index, mode) for index in (1, 2, 3) for mode in ("off", "on")])
        self.assertEqual([attempt.result for attempt in self.attempts()], responses)
        self.assertEqual((self.events[-1].completed, self.events[-1].reason), (6, "completed"))

    def test_redacts_echoed_active_key_and_keeps_original_response(self) -> None:
        raw = response(content="answer active-key", reasoning="active-key reasoning", error="failure active-key")
        self.respond = lambda model, index, mode: raw
        self.queue()
        for attempt in self.attempts():
            assert attempt.result is not None
            for text in (attempt.result.content, attempt.result.reasoning, attempt.result.error):
                self.assertNotIn("active-key", text)
                self.assertIn("[REDACTED]", text)
        self.assertEqual(raw.content, "answer active-key")

    def test_worker_exceptions_propagate_without_unsupported_finding(self) -> None:
        def fail(model: str, index: int, mode: str) -> StreamResult:
            raise RuntimeError("endpoint transport failed")

        self.respond = fail
        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            self.queue()
        self.assertEqual(self.attempts(), [])
        self.assertEqual(self.events[-1].kind, "probe_started")


if __name__ == "__main__":
    unittest.main()
