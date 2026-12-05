from __future__ import annotations

import hashlib
import json
import threading
import unittest
from collections.abc import Callable, Iterator, Mapping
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
    ReasoningSummary,
    ReasoningTarget,
    ReasoningVariant,
    classify_reasoning_acceptance,
    classify_reasoning_result,
    endpoint_scope,
    lookup_reasoning_declaration,
    matching_reasoning_preset,
    reasoning_preset_controls,
    reasoning_presets,
    reasoning_variants,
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


def _event(payload: object) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks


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

    def test_reasoning_variants_catalogue_dedup_and_single_mode(self) -> None:
        chat_expected = (
            ReasoningVariant(off_json='{"reasoning_effort":"none"}', on_json='{"reasoning_effort":"high"}'),
            ReasoningVariant(off_json='{"reasoning":{"effort":"none"}}', on_json='{"reasoning":{"effort":"high"}}'),
            ReasoningVariant(off_json='{"reasoning":{"enabled":false}}', on_json='{"reasoning":{"enabled":true}}'),
            ReasoningVariant(off_json='{"thinking":{"type":"disabled"}}', on_json='{"thinking":{"type":"enabled"}}'),
            ReasoningVariant(off_json='{"enable_thinking":false}', on_json='{"enable_thinking":true}'),
            ReasoningVariant(off_json='{"chat_template_kwargs":{"enable_thinking":false}}', on_json='{"chat_template_kwargs":{"enable_thinking":true}}'),
            ReasoningVariant(off_json='{"chat_template_kwargs":{"thinking":false}}', on_json='{"chat_template_kwargs":{"thinking":true}}'),
        )
        nested_target = target()
        chat_variants = reasoning_variants(nested_target, protocol=CHAT_COMPLETIONS)
        self.assertEqual(len(chat_variants), 7)
        self.assertEqual(len(chat_variants) * len(PROMPTS) * 2, 42)
        self.assertEqual(chat_variants[0], ReasoningVariant(off_json=nested_target.off_json, on_json=nested_target.on_json))
        self.assertEqual(chat_variants, (chat_expected[1], chat_expected[0], *chat_expected[2:]))

        responses_variants = reasoning_variants(nested_target, protocol=RESPONSES)
        self.assertEqual(len(responses_variants), 2)
        self.assertEqual(len(responses_variants) * len(PROMPTS) * 2, 12)
        self.assertEqual(responses_variants, (chat_expected[1], chat_expected[2]))

        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            single = reasoning_variants(
                replace(nested_target, off_json='{\n  "reasoning": {"effort": "none"}\n}'),
                protocol=protocol,
                sweep=False,
            )
            self.assertEqual(single, (chat_expected[1],))
            self.assertEqual(len(single) * len(PROMPTS) * 2, 6)

        enabled_effort = replace(
            nested_target,
            off_json='{"reasoning":{"enabled":false}}',
            on_json='{"reasoning":{"enabled":true,"effort":"high"}}',
        )
        enabled_effort_variant = ReasoningVariant(off_json='{"reasoning":{"enabled":false}}', on_json='{"reasoning":{"effort":"high","enabled":true}}')
        chat_enabled_effort = reasoning_variants(enabled_effort, protocol=CHAT_COMPLETIONS)
        self.assertEqual(len(chat_enabled_effort), 8)
        self.assertEqual(len(chat_enabled_effort) * len(PROMPTS) * 2, 48)
        self.assertEqual(chat_enabled_effort, (enabled_effort_variant, *chat_expected))
        self.assertEqual(sum(variant.off_json == '{"reasoning":{"enabled":false}}' for variant in chat_enabled_effort), 2)

        resp_enabled_effort = reasoning_variants(enabled_effort, protocol=RESPONSES)
        self.assertEqual(len(resp_enabled_effort), 3)
        self.assertEqual(len(resp_enabled_effort) * len(PROMPTS) * 2, 18)
        self.assertEqual(resp_enabled_effort, (enabled_effort_variant, chat_expected[1], chat_expected[2]))

        low_nested = replace(nested_target, on_json='{"reasoning":{"effort":"low"}}')
        low_chat = reasoning_variants(low_nested, protocol=CHAT_COMPLETIONS)
        self.assertEqual(len(low_chat), 7)
        self.assertEqual(json.loads(low_chat[1].on_json), {"reasoning_effort": "low"})
        for index in range(2, 7):
            self.assertNotIn("effort", low_chat[index].on_json)

        low_openai = replace(nested_target, off_json='{"reasoning_effort":"none"}', on_json='{"reasoning_effort":"low"}')
        self.assertEqual(json.loads(reasoning_variants(low_openai, protocol=CHAT_COMPLETIONS)[1].on_json), {"reasoning": {"effort": "low"}})

        low_enabled_effort = replace(nested_target, off_json='{"reasoning":{"enabled":false}}', on_json='{"reasoning":{"enabled":true,"effort":"low"}}')
        low_resp = reasoning_variants(low_enabled_effort, protocol=RESPONSES)
        self.assertEqual(json.loads(low_resp[1].on_json), {"reasoning": {"effort": "low"}})
        self.assertEqual(json.loads(low_resp[2].on_json), {"reasoning": {"enabled": True}})

        bool_configured = replace(nested_target, off_json='{"thinking":{"type":"disabled"}}', on_json='{"thinking":{"type":"enabled"}}')
        bool_variants = reasoning_variants(bool_configured, protocol=CHAT_COMPLETIONS)
        self.assertEqual(len(bool_variants), 7)
        self.assertEqual(bool_variants[0], chat_expected[3])
        self.assertEqual(json.loads(bool_variants[1].on_json), {"reasoning_effort": "high"})
        self.assertEqual(json.loads(bool_variants[2].on_json), {"reasoning": {"effort": "high"}})

        with self.assertRaisesRegex(ValueError, "Protocol"):
            reasoning_variants(nested_target, protocol="other")
        with self.assertRaisesRegex(ValueError, "Chat Completions"):
            reasoning_variants(low_openai, protocol=RESPONSES)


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

    def test_sourced_optional_model_lacking_none_gets_exploratory_effort_variants(self) -> None:
        off, on = reasoning_preset_controls("Thinking type", protocol=CHAT_COMPLETIONS)
        saved = replace(declaration(protocol=CHAT_COMPLETIONS), off_json=off, on_json=on)
        eligibility = self.resolve({"mandatory": False, "supported_efforts": ["low", "high"]}, saved)
        self.assertEqual(eligibility.status, "eligible")
        assert eligibility.target is not None
        original_claim = eligibility.target.claim_json
        variants = reasoning_variants(eligibility.target, protocol=CHAT_COMPLETIONS)
        self.assertEqual(len(variants), 7)
        self.assertEqual(variants[0], ReasoningVariant(off_json=off, on_json=on))
        self.assertIn(ReasoningVariant(off_json='{"reasoning_effort":"none"}', on_json='{"reasoning_effort":"high"}'), variants)
        self.assertIn(ReasoningVariant(off_json='{"reasoning":{"effort":"none"}}', on_json='{"reasoning":{"effort":"high"}}'), variants)
        self.assertEqual(eligibility.target.claim_json, original_claim)


class SummaryTests(unittest.TestCase):
    def variants(self, *models: str, count: int = 1) -> dict[str, tuple[ReasoningVariant, ...]]:
        names = models or ("model-a",)
        return {model: reasoning_variants(target(model), protocol=CHAT_COMPLETIONS)[:count] for model in names}

    def slots(
        self,
        off: StreamResult | None = None,
        on: StreamResult | None = None,
        *,
        model: str = "model-a",
        variant_index: int = 0,
    ) -> list[ReasoningAttempt]:
        return [
            ReasoningAttempt(
                model=model,
                variant_index=variant_index,
                prompt_index=index,
                mode=mode,
                result=off if mode == "off" and off is not None else on if mode == "on" and on is not None else response(),
            )
            for index in (1, 2, 3)
            for mode in ("off", "on")
        ]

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
                summary = summarize_reasoning(self.slots(off, on), self.variants())[0]
                self.assertEqual(
                    (summary.variant_index, summary.off_acceptance, summary.on_acceptance, summary.off_status, summary.on_status, summary.attempted, summary.resolved),
                    (0, "Accepted", "Accepted", off_status, on_status, 6, 6),
                )

    def test_one_unknown_slot_prevents_negative_conclusion(self) -> None:
        samples = [
            response(reasoning_tokens=None), response(reasoning_tokens=True), response(reasoning_tokens=-1),
            response(reasoning_tokens=0.0), response(refused=True), response(finish_reason="content_filter"),
            response(finish_reason="length"), response(stream_complete=False), response(content=" \n"),
            response(status="error", error="transport"), response(status="cancelled"),
            response(status="timeout"), response(http_status=500), response(finish_reason=None),
        ]
        for sample in samples:
            for mode in ("off", "on"):
                with self.subTest(sample=sample, mode=mode):
                    slots = self.slots()
                    index = 0 if mode == "off" else 1
                    slots[index] = replace(slots[index], result=sample)
                    summary = summarize_reasoning(slots, self.variants())[0]
                    self.assertEqual(summary.off_status if mode == "off" else summary.on_status, "Inconclusive")
                    self.assertEqual(classify_reasoning_acceptance(sample), "Accepted" if sample.http_status == 200 else "Unknown")
                    self.assertEqual(summary.off_acceptance if mode == "off" else summary.on_acceptance, "Accepted")
        incomplete = summarize_reasoning(self.slots()[:-2], self.variants())[0]
        self.assertEqual((incomplete.off_acceptance, incomplete.off_status), ("Accepted", "Inconclusive"))

        unknown_only = (
            response(status="error", http_status=None, error="Connection failed: refused"),
            response(status="http_error", http_status=401),
            response(status="http_error", http_status=403),
            response(status="http_error", http_status=429),
            response(status="http_error", http_status=500),
        )
        for sample in unknown_only:
            with self.subTest(http_status=sample.http_status):
                self.assertEqual(classify_reasoning_acceptance(sample), "Unknown")
                summary = summarize_reasoning(
                    [ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=sample)],
                    self.variants(),
                )[0]
                self.assertEqual((summary.off_acceptance, summary.off_status, summary.on_acceptance, summary.on_status), ("Unknown", "Inconclusive", "Unknown", "Inconclusive"))

    def test_positive_evidence_survives_incomplete_and_later_failure(self) -> None:
        for evidence in ({"reasoning_tokens": 1}, {"reasoning": " separate reasoning "}, {"reasoning_signals": ("reasoning.signature",)}):
            for terminal in ({"finish_reason": "length"}, {"status": "timeout", "stream_complete": False}, {"status": "cancelled", "stream_complete": False}, {"refused": True}):
                with self.subTest(evidence=evidence, terminal=terminal):
                    positive = response(**evidence, **terminal)
                    slots = [
                        ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=positive),
                        ReasoningAttempt(model="model-a", variant_index=0, prompt_index=2, mode="off", result=response(status="error", http_status=500)),
                        ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="on", result=positive),
                    ]
                    summary = summarize_reasoning(slots, self.variants())[0]
                    self.assertEqual((summary.off_acceptance, summary.on_acceptance), ("Accepted", "Accepted"))
                    self.assertEqual(summary.off_status, "Reasoning observed despite off")
                    self.assertEqual(summary.on_status, "Reasoning observed")
                    self.assertEqual(classify_reasoning_acceptance(positive), "Accepted")
                    self.assertEqual(classify_reasoning_acceptance(replace(positive, http_status=500)), "Unknown")
                    self.assertEqual(classify_reasoning_result(replace(positive, http_status=500)), "unknown")

    def test_rejection_precedence_and_resolved_counts(self) -> None:
        rejected = response(status="http_error", http_status=422)
        self.assertEqual(classify_reasoning_acceptance(rejected), "Rejected")
        slots = [ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=rejected)] + [
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=index, mode="off", skip_reason=REJECTION_SKIP_REASON)
            for index in (2, 3)
        ]
        slots += [
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="on", result=response(reasoning_tokens=4)),
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=2, mode="on", result=rejected),
        ]
        summary, empty = summarize_reasoning(slots, self.variants("model-a", "model-b"))
        self.assertEqual(
            (summary.off_acceptance, summary.on_acceptance, summary.off_status, summary.on_status, summary.attempted, summary.resolved),
            ("Rejected", "Mixed", "Request rejected", "Reasoning observed", 3, 5),
        )
        self.assertEqual(
            (empty.off_acceptance, empty.on_acceptance, empty.off_status, empty.on_status, empty.attempted, empty.resolved),
            ("Unknown", "Unknown", "Inconclusive", "Inconclusive", 0, 0),
        )
        arbitrary = summarize_reasoning(
            [ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", skip_reason="arbitrary")],
            self.variants(),
        )[0]
        self.assertEqual((arbitrary.off_acceptance, arbitrary.resolved), ("Unknown", 0))

        mixed_no_positive = summarize_reasoning(
            [
                ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=response()),
                ReasoningAttempt(model="model-a", variant_index=0, prompt_index=2, mode="off", result=response(status="http_error", http_status=400)),
                ReasoningAttempt(model="model-a", variant_index=0, prompt_index=3, mode="off", skip_reason=REJECTION_SKIP_REASON),
            ],
            self.variants(),
        )[0]
        self.assertEqual((mixed_no_positive.off_acceptance, mixed_no_positive.off_status, mixed_no_positive.attempted, mixed_no_positive.resolved), ("Mixed", "Request rejected", 2, 3))

        rejected_with_server_error = summarize_reasoning(
            [
                ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=response(status="http_error", http_status=400)),
                ReasoningAttempt(model="model-a", variant_index=0, prompt_index=2, mode="off", result=response(status="http_error", http_status=500)),
            ],
            self.variants(),
        )[0]
        self.assertEqual((rejected_with_server_error.off_acceptance, rejected_with_server_error.off_status), ("Rejected", "Request rejected"))

    def test_variant_isolation_and_mapping_order(self) -> None:
        variants_by_model = {
            "model-b": reasoning_variants(target("model-b"), protocol=CHAT_COMPLETIONS)[:2],
            "model-a": reasoning_variants(target("model-a"), protocol=CHAT_COMPLETIONS)[:3],
        }
        attempts = [
            *self.slots(model="model-a", variant_index=0),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=1, mode="off", result=response()),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=2, mode="off", result=response()),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=1, mode="on", result=response(status="http_error", http_status=422)),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=2, mode="on", skip_reason=REJECTION_SKIP_REASON),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=3, mode="on", skip_reason=REJECTION_SKIP_REASON),
            ReasoningAttempt(model="model-a", variant_index=9, prompt_index=1, mode="off", result=response(reasoning_tokens=5)),
            ReasoningAttempt(model="model-b", variant_index=0, prompt_index=1, mode="off", result=response(reasoning_tokens=3)),
            ReasoningAttempt(model="model-b", variant_index=0, prompt_index=1, mode="on", result=response()),
            ReasoningAttempt(model="unknown", variant_index=0, prompt_index=1, mode="off", result=response(reasoning_tokens=9)),
        ]
        summaries = summarize_reasoning(attempts, variants_by_model)
        self.assertEqual([(item.model, item.variant_index) for item in summaries], [("model-b", 0), ("model-b", 1), ("model-a", 0), ("model-a", 1), ("model-a", 2)])
        b0, b1, a0, a1, a2 = summaries
        self.assertEqual((b0.off_acceptance, b0.on_acceptance, b0.off_status, b0.on_status, b0.attempted, b0.resolved), ("Accepted", "Accepted", "Reasoning observed despite off", "Inconclusive", 2, 2))
        self.assertEqual((b1.off_acceptance, b1.on_acceptance, b1.off_status, b1.on_status, b1.attempted, b1.resolved), ("Unknown", "Unknown", "Inconclusive", "Inconclusive", 0, 0))
        self.assertEqual((a0.off_acceptance, a0.on_acceptance, a0.off_status, a0.on_status, a0.attempted, a0.resolved), ("Accepted", "Accepted", "Off observed", "Enabled reasoning not observed", 6, 6))
        self.assertEqual((a1.off_acceptance, a1.on_acceptance, a1.off_status, a1.on_status, a1.attempted, a1.resolved), ("Accepted", "Rejected", "Inconclusive", "Request rejected", 3, 5))
        self.assertEqual((a2.off_acceptance, a2.on_acceptance, a2.off_status, a2.on_status, a2.attempted, a2.resolved), ("Unknown", "Unknown", "Inconclusive", "Inconclusive", 0, 0))


class QueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = httpx.Client(trust_env=False)
        self.addCleanup(self.client.close)
        self.stop = threading.Event()
        self.events: list[ReasoningProgress] = []
        self.calls: list[tuple[str, int, int, str]] = []
        self.call_payloads: list[tuple[str, int, int, str, str]] = []
        self.config = ReasoningConfig()
        self.respond: Callable[[str, int, int, str], StreamResult] = lambda model, variant_index, index, mode: response()
        self._active_targets: dict[str, ReasoningTarget] = {}
        self._active_probe: tuple[str | None, int | None, int | None, str | None] | None = None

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
        self.assertIsNotNone(reasoning_fields)
        assert reasoning_fields is not None
        index = PROMPTS.index(prompt) + 1
        payload_json = encoded(dict(reasoning_fields))
        variants = reasoning_variants(self._active_targets[model], protocol=self.config.protocol, sweep=self.config.sweep)
        matches = [
            (variant_index, mode)
            for variant_index, variant in enumerate(variants)
            for mode, expected_json in (("off", variant.off_json), ("on", variant.on_json))
            if payload_json == expected_json
        ]
        self.assertTrue(matches, f"Unexpected reasoning fields for {model}: {payload_json}")
        if len(matches) == 1:
            variant_index, mode = matches[0]
        else:
            assert self._active_probe is not None and self._active_probe[1] is not None and self._active_probe[3] is not None
            variant_index, mode = self._active_probe[1], self._active_probe[3]
            self.assertIn((variant_index, mode), matches)
        self.assertEqual(self._active_probe, (model, variant_index, index, mode))
        self.calls.append((model, variant_index, index, mode))
        self.call_payloads.append((model, variant_index, index, mode, payload_json))
        return self.respond(model, variant_index, index, mode)

    def queue(self, targets: list[ReasoningTarget] | None = None, emit: Callable[[ReasoningProgress], None] | None = None) -> None:
        run_targets = [target()] if targets is None else targets
        self._active_targets = {item.model: item for item in run_targets}
        self._active_probe = None
        sink = self.events.append if emit is None else emit

        def capture_emit(event: ReasoningProgress) -> None:
            if event.kind == "probe_started":
                self._active_probe = (event.model, event.variant_index, event.prompt_index, event.mode)
            sink(event)

        with patch("llm_model_tester.reasoning.measure_stream", side_effect=self.measure):
            run_reasoning_queue(
                self.client,
                run_targets,
                base_url="https://example.test/v1",
                api_key="active-key",
                config=self.config,
                emit=capture_emit,
                stop=self.stop,
            )

    def attempts(self) -> list[ReasoningAttempt]:
        return [event.attempt for event in self.events if event.attempt is not None]

    def test_fixed_suite_and_model_major_paired_order(self) -> None:
        self.assertEqual(PROMPT_SUITE, "reasoning-controls-v1")
        self.assertEqual(PROMPTS, (
            "Compute 739 * 863 + 587 * 419 - 268 * 347. Return only the integer.",
            "Five people A, B, C, D, and E occupy seats 1 through 5, one per seat. A is left of C. B is immediately right of D. E is not in an end seat. C is in seat 5. D is not in seat 1. List every valid left-to-right ordering, one per line, and nothing else.",
            "Find the minimum-cost path from S to T in this directed graph: S->A costs 4; S->B costs 2; B->A costs 1; A->C costs 5; B->C costs 8; B->D costs 10; C->D costs 2; D->T costs 3; C->T costs 6; A->T costs 15. Return only the total cost and the path.",
        ))
        for protocol, sweep, expected_count in ((CHAT_COMPLETIONS, True, 7), (RESPONSES, True, 2), (CHAT_COMPLETIONS, False, 1)):
            with self.subTest(protocol=protocol, sweep=sweep):
                self.events.clear()
                self.calls.clear()
                self.call_payloads.clear()
                self.config = ReasoningConfig(max_tokens=123, timeout_s=23.0, protocol=protocol, sweep=sweep)
                run_targets = [target("model-a"), target("model-b")]
                self.queue(run_targets)
                expected = [
                    (model, variant_index, index, mode)
                    for model in ("model-a", "model-b")
                    for variant_index in range(expected_count)
                    for index in (1, 2, 3)
                    for mode in ("off", "on")
                ]
                expected_total = expected_count * 12
                self.assertEqual(self.calls, expected)
                variants_by_model = {item.model: reasoning_variants(item, protocol=protocol, sweep=sweep) for item in run_targets}
                expected_payloads = [
                    (model, variant_index, index, mode, variant.off_json if mode == "off" else variant.on_json)
                    for model in ("model-a", "model-b")
                    for variant_index, variant in enumerate(variants_by_model[model])
                    for index in (1, 2, 3)
                    for mode in ("off", "on")
                ]
                self.assertEqual(self.call_payloads, expected_payloads)
                self.assertEqual([event.completed for event in self.events if event.kind == "probe_finished"], list(range(1, expected_total + 1)))
                self.assertEqual([event.completed for event in self.events if event.kind == "probe_started"], list(range(expected_total)))
                self.assertEqual(
                    [event.variant_index for event in self.events if event.kind == "probe_started"],
                    [variant_index for _, variant_index, _, _ in expected],
                )
                self.assertEqual(
                    [event.variant_index for event in self.events if event.kind == "probe_finished"],
                    [variant_index for _, variant_index, _, _ in expected],
                )
                self.assertEqual([event.model for event in self.events if event.kind == "model_started"], ["model-a", "model-b"])
                self.assertTrue(all(event.variant_index is None for event in self.events if event.kind in ("model_started", "queue_done")))
                self.assertTrue(all(event.total == expected_total for event in self.events))
                self.assertEqual((self.events[-1].kind, self.events[-1].reason, self.events[-1].completed), ("queue_done", "completed", expected_total))
                self.assertEqual([event.completed for event in self.events], sorted(event.completed for event in self.events))

        self.events.clear()
        self.calls.clear()
        self.call_payloads.clear()
        self.config = ReasoningConfig()
        mixed = [
            replace(target("model-a"), off_json='{"reasoning":{"enabled":false}}', on_json='{"reasoning":{"enabled":true,"effort":"high"}}'),
            target("model-b"),
        ]
        self.queue(mixed)
        self.assertEqual(len(self.calls), 90)
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (90, 90, "completed"))

    def test_invalid_target_anywhere_blocks_all_traffic(self) -> None:
        unsafe = replace(target("model-b"), on_json='{"model":"other"}')
        for sweep in (True, False):
            with self.subTest(sweep=sweep):
                self.calls.clear()
                self.events.clear()
                self.config = ReasoningConfig(sweep=sweep)
                with self.assertRaisesRegex(ValueError, "On controls"):
                    self.queue([target(), unsafe])
                self.assertEqual(self.calls, [])
                self.assertEqual(self.events, [])

    def test_only_eligible_resolved_models_enter_queue(self) -> None:
        offerings = [discovered(), discovered({"supported_efforts": ["low"]}), discovered({"mandatory": True}), DiscoveredModel("conflict", (encoded({"mandatory": False}), encoded({"mandatory": True})))]
        targets = [result.target for model in offerings if (result := resolve_reasoning_target(model, None, protocol=CHAT_COMPLETIONS)).target is not None]
        self.queue(targets)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [ReasoningProgress(kind="queue_done", completed=0, total=0, reason="completed")])

    def test_direction_rejection_skips_only_that_direction(self) -> None:
        run_targets = [target("model-a"), target("model-b")]
        variants_by_model = {item.model: reasoning_variants(item, protocol=CHAT_COMPLETIONS) for item in run_targets}
        for code in (400, 422):
            for rejected_mode in ("off", "on"):
                with self.subTest(code=code, mode=rejected_mode):
                    self.calls.clear()
                    self.events.clear()
                    self.respond = lambda model, variant_index, index, mode: (
                        response(status="http_error", http_status=code)
                        if model == "model-a" and variant_index == 1 and mode == rejected_mode
                        else response()
                    )
                    self.queue(run_targets)
                    expected = [
                        (model, variant_index, index, mode)
                        for model in ("model-a", "model-b")
                        for variant_index in range(7)
                        for index in (1, 2, 3)
                        for mode in ("off", "on")
                        if not (model == "model-a" and variant_index == 1 and mode == rejected_mode and index > 1)
                    ]
                    self.assertEqual(self.calls, expected)
                    attempts = self.attempts()
                    self.assertEqual(len(attempts), 84)
                    skipped = [attempt for attempt in attempts if attempt.skip_reason]
                    self.assertEqual([(attempt.model, attempt.variant_index, attempt.prompt_index, attempt.mode) for attempt in skipped], [("model-a", 1, 2, rejected_mode), ("model-a", 1, 3, rejected_mode)])
                    self.assertTrue(all(attempt.result is None and attempt.skip_reason == REJECTION_SKIP_REASON for attempt in skipped))
                    summaries = {(item.model, item.variant_index): item for item in summarize_reasoning(attempts, variants_by_model)}
                    rejected_summary = summaries[("model-a", 1)]
                    self.assertEqual((rejected_summary.attempted, rejected_summary.resolved), (4, 6))
                    self.assertEqual(
                        (rejected_summary.off_acceptance, rejected_summary.off_status),
                        ("Rejected", "Request rejected") if rejected_mode == "off" else ("Accepted", "Off observed"),
                    )
                    self.assertEqual(
                        (rejected_summary.on_acceptance, rejected_summary.on_status),
                        ("Rejected", "Request rejected") if rejected_mode == "on" else ("Accepted", "Enabled reasoning not observed"),
                    )
                    for key, item in summaries.items():
                        if key != ("model-a", 1):
                            self.assertEqual((item.off_acceptance, item.on_acceptance, item.off_status, item.on_status, item.attempted, item.resolved), ("Accepted", "Accepted", "Off observed", "Enabled reasoning not observed", 6, 6))
                    self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (84, 84, "completed"))

        for first_tokens, expected_off_status in ((5, "Reasoning observed despite off"), (0, "Request rejected")):
            with self.subTest(first_tokens=first_tokens):
                self.calls.clear()
                self.events.clear()
                self.respond = lambda model, variant_index, index, mode: (
                    response(reasoning_tokens=first_tokens)
                    if variant_index == 0 and mode == "off" and index == 1
                    else response(status="http_error", http_status=400)
                    if variant_index == 0 and mode == "off" and index == 2
                    else response()
                )
                self.queue()
                attempts = self.attempts()
                skipped = [attempt for attempt in attempts if attempt.skip_reason]
                self.assertEqual([(attempt.variant_index, attempt.prompt_index, attempt.mode) for attempt in skipped], [(0, 3, "off")])
                variants = {"model-a": reasoning_variants(target(), protocol=CHAT_COMPLETIONS)}
                summaries = summarize_reasoning(attempts, variants)
                self.assertEqual((summaries[0].off_acceptance, summaries[0].off_status, summaries[0].attempted, summaries[0].resolved), ("Mixed", expected_off_status, 5, 6))
                for summary in summaries[1:]:
                    self.assertEqual((summary.off_acceptance, summary.off_status, summary.attempted, summary.resolved), ("Accepted", "Off observed", 6, 6))

    def test_auth_stops_queue_retaining_response(self) -> None:
        run_targets = [target(), target("model-b")]
        variants = {item.model: reasoning_variants(item, protocol=CHAT_COMPLETIONS) for item in run_targets}
        for code in (401, 403):
            with self.subTest(code=code):
                self.calls.clear()
                self.events.clear()
                self.respond = lambda model, variant_index, index, mode: response(status="http_error", http_status=code)
                self.queue(run_targets)
                self.assertEqual(self.calls, [("model-a", 0, 1, "off")])
                self.assertEqual(self.attempts()[0].result.http_status, code)
                self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (1, 84, "auth"))

        self.calls.clear()
        self.events.clear()
        self.respond = lambda model, variant_index, index, mode: (
            response(status="http_error", http_status=401) if variant_index == 1 else response()
        )
        self.queue(run_targets)
        self.assertEqual(len(self.calls), 7)
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (7, 84, "auth"))
        summaries = summarize_reasoning(self.attempts(), variants)
        self.assertEqual((summaries[0].off_acceptance, summaries[0].on_acceptance, summaries[0].off_status, summaries[0].on_status), ("Accepted", "Accepted", "Off observed", "Enabled reasoning not observed"))
        self.assertEqual((summaries[1].off_acceptance, summaries[1].off_status, summaries[1].attempted), ("Unknown", "Inconclusive", 1))
        self.assertTrue(all((item.off_acceptance, item.on_acceptance, item.off_status, item.on_status, item.attempted) == ("Unknown", "Unknown", "Inconclusive", "Inconclusive", 0) for item in summaries[2:]))

    def test_stop_before_first_between_modes_and_at_dispatch(self) -> None:
        self.stop.set()
        self.queue()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.events, [ReasoningProgress(kind="queue_done", completed=0, total=42, reason="stopped")])
        self.stop.clear()
        self.events.clear()

        def emit(event: ReasoningProgress) -> None:
            self.events.append(event)
            if event.kind == "probe_finished":
                self.stop.set()

        self.queue(emit=emit)
        self.assertEqual(self.calls, [("model-a", 0, 1, "off")])
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (1, 42, "stopped"))
        variants = {"model-a": reasoning_variants(target(), protocol=CHAT_COMPLETIONS)}
        summaries = summarize_reasoning(self.attempts(), variants)
        self.assertEqual((summaries[0].off_acceptance, summaries[0].on_acceptance, summaries[0].attempted), ("Accepted", "Unknown", 1))
        self.assertTrue(all(item.off_acceptance == "Unknown" and item.off_status == "Inconclusive" and item.attempted == 0 for item in summaries[1:]))
        self.stop.clear()
        self.events.clear()
        self.calls.clear()

        def stop_at_dispatch(event: ReasoningProgress) -> None:
            self.events.append(event)
            if event.kind == "probe_started":
                self.stop.set()

        self.queue(emit=stop_at_dispatch)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (0, 42, "stopped"))
        self.stop.clear()
        self.events.clear()
        self.calls.clear()

        def stop_between_variants(event: ReasoningProgress) -> None:
            self.events.append(event)
            if event.kind == "probe_finished" and event.variant_index == 0 and event.prompt_index == 3 and event.mode == "on":
                self.stop.set()

        self.queue(emit=stop_between_variants)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (6, 42, "stopped"))
        summaries = summarize_reasoning(self.attempts(), variants)
        self.assertEqual((summaries[0].off_acceptance, summaries[0].on_acceptance, summaries[0].off_status, summaries[0].on_status, summaries[0].attempted), ("Accepted", "Accepted", "Off observed", "Enabled reasoning not observed", 6))
        self.assertTrue(all((item.off_acceptance, item.on_acceptance, item.off_status, item.on_status, item.attempted) == ("Unknown", "Unknown", "Inconclusive", "Inconclusive", 0) for item in summaries[1:]))

    def test_cancelled_result_retains_partial_positive_evidence(self) -> None:
        partial = response(status="cancelled", reasoning_tokens=7, stream_complete=False)
        self.respond = lambda model, variant_index, index, mode: partial
        self.queue()
        self.assertIs(self.attempts()[0].result, partial)
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (1, 42, "stopped"))
        variants = {"model-a": reasoning_variants(target(), protocol=CHAT_COMPLETIONS)}
        summaries = summarize_reasoning(self.attempts(), variants)
        self.assertEqual((summaries[0].off_acceptance, summaries[0].on_acceptance, summaries[0].off_status, summaries[0].on_status), ("Accepted", "Unknown", "Reasoning observed despite off", "Inconclusive"))
        self.assertTrue(all((item.off_acceptance, item.on_acceptance, item.off_status, item.on_status) == ("Unknown", "Unknown", "Inconclusive", "Inconclusive") for item in summaries[1:]))

    def test_ordinary_failures_continue_without_retry(self) -> None:
        responses = [response(status="timeout", stream_complete=False), response(status="http_error", http_status=429), response(status="http_error", http_status=500), response(status="error", http_status=None), response(), response()]
        self.config = ReasoningConfig(sweep=False)
        self.respond = lambda model, variant_index, index, mode: responses[len(self.calls) - 1]
        self.queue()
        self.assertEqual(self.calls, [("model-a", 0, index, mode) for index in (1, 2, 3) for mode in ("off", "on")])
        self.assertEqual([attempt.result for attempt in self.attempts()], responses)
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (6, 6, "completed"))
        summary = summarize_reasoning(self.attempts(), {"model-a": reasoning_variants(target(), protocol=CHAT_COMPLETIONS, sweep=False)})[0]
        self.assertEqual((summary.off_acceptance, summary.on_acceptance, summary.off_status, summary.on_status), ("Accepted", "Accepted", "Inconclusive", "Inconclusive"))

    def test_redacts_echoed_active_key_and_keeps_original_response(self) -> None:
        raw = response(content="answer active-key", reasoning="active-key reasoning", error="failure active-key")
        self.respond = lambda model, variant_index, index, mode: raw
        self.queue()
        for attempt in self.attempts():
            assert attempt.result is not None
            for text in (attempt.result.content, attempt.result.reasoning, attempt.result.error):
                self.assertNotIn("active-key", text)
                self.assertIn("[REDACTED]", text)
        self.assertEqual(raw.content, "answer active-key")

    def test_worker_exceptions_propagate_without_unsupported_finding(self) -> None:
        def fail(model: str, variant_index: int, index: int, mode: str) -> StreamResult:
            raise RuntimeError("endpoint transport failed")

        self.respond = fail
        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            self.queue()
        self.assertEqual(self.attempts(), [])
        self.assertEqual(self.events[-1].kind, "probe_started")

    def test_transport_backed_dialect_selective_sweep(self) -> None:
        captured_bodies: list[dict[str, object]] = []

        def sse(chunks: list[bytes], status: int = 200) -> httpx.Response:
            return httpx.Response(status, headers={"content-type": "text/event-stream"}, stream=_Chunks(chunks))

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(request.headers.get("authorization"), "Bearer active-key")
            body = json.loads(request.content)
            captured_bodies.append(body)
            if body.get("reasoning_effort") == "none":
                return httpx.Response(422, headers={"content-type": "application/json"}, stream=_Chunks([b'{"error":"Unsupported reasoning_effort"}']))
            if "reasoning" in body and body["reasoning"] in ({"effort": "none"}, {"effort": "high"}):
                return sse([
                    _event({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 8}}}),
                    b"data: [DONE]\n\n",
                ])
            if "enable_thinking" in body:
                tokens = 0 if body["enable_thinking"] is False else 8
                return sse([
                    _event({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}], "usage": {"completion_tokens": tokens + 1, "completion_tokens_details": {"reasoning_tokens": tokens}}}),
                    b"data: [DONE]\n\n",
                ])
            return sse([
                _event({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}),
                b"data: [DONE]\n\n",
            ])

        events: list[ReasoningProgress] = []
        config = ReasoningConfig()
        with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
            run_reasoning_queue(
                client,
                [target()],
                base_url="https://example.test/v1",
                api_key="active-key",
                config=config,
                emit=events.append,
                stop=self.stop,
            )

        self.assertEqual(events[-1], ReasoningProgress(kind="queue_done", completed=42, total=42, reason="completed"))
        self.assertEqual(len(captured_bodies), 40)
        self.assertTrue(all(body["stream"] is True and body["stream_options"] == {"include_usage": True} for body in captured_bodies))
        attempts = [event.attempt for event in events if event.attempt is not None]
        skipped = [attempt for attempt in attempts if attempt.skip_reason]
        self.assertEqual(
            [(attempt.variant_index, attempt.prompt_index, attempt.mode, attempt.skip_reason) for attempt in skipped],
            [(1, index, "off", REJECTION_SKIP_REASON) for index in (2, 3)],
        )
        self.assertEqual(
            [(attempt.prompt_index, attempt.mode) for attempt in attempts
             if attempt.variant_index == 1 and attempt.mode == "on" and attempt.result is not None],
            [(index, "on") for index in (1, 2, 3)],
        )
        variants = reasoning_variants(target(), protocol=CHAT_COMPLETIONS)
        summaries = summarize_reasoning(attempts, {"model-a": variants})
        self.assertEqual(len(summaries), 7)
        self.assertEqual(
            (summaries[0].off_acceptance, summaries[0].off_status, summaries[0].on_acceptance, summaries[0].on_status, summaries[0].attempted, summaries[0].resolved),
            ("Accepted", "Reasoning observed despite off", "Accepted", "Reasoning observed", 6, 6),
        )
        self.assertEqual(
            (summaries[1].off_acceptance, summaries[1].off_status, summaries[1].on_acceptance, summaries[1].on_status, summaries[1].attempted, summaries[1].resolved),
            ("Rejected", "Request rejected", "Accepted", "Inconclusive", 4, 6),
        )
        self.assertEqual(
            (summaries[4].off_acceptance, summaries[4].off_status, summaries[4].on_acceptance, summaries[4].on_status, summaries[4].attempted, summaries[4].resolved),
            ("Accepted", "Off observed", "Accepted", "Reasoning observed", 6, 6),
        )
        for index in (2, 3, 5, 6):
            self.assertEqual(
                (summaries[index].off_acceptance, summaries[index].off_status, summaries[index].on_acceptance, summaries[index].on_status, summaries[index].attempted, summaries[index].resolved),
                ("Accepted", "Inconclusive", "Accepted", "Inconclusive", 6, 6),
            )


if __name__ == "__main__":
    unittest.main()
