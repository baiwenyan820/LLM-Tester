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
    ReasoningAttempt,
    ReasoningConfig,
    ReasoningEligibility,
    ReasoningOverride,
    ReasoningProgress,
    ReasoningTarget,
    ReasoningVariant,
    classify_reasoning_acceptance,
    classify_reasoning_result,
    endpoint_scope,
    lookup_reasoning_override,
    matching_reasoning_preset,
    reasoning_preset_controls,
    reasoning_presets,
    reasoning_variants,
    resolve_reasoning_target,
    run_reasoning_queue,
    summarize_reasoning,
    validate_reasoning_controls,
)
from llm_model_tester.reasoning_catalog import CATALOG_REVISION, lookup_support


def encoded(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def discovered(claim: dict[str, object] | None = None, *, model: str = "model-a") -> DiscoveredModel:
    return DiscoveredModel(model, () if claim is None else (encoded(claim),))


def override(*, model: str = "model-a", protocol: str = CHAT_COMPLETIONS) -> ReasoningOverride:
    off, on = reasoning_preset_controls("Reasoning effort", protocol=protocol)
    return ReasoningOverride("profile-a", endpoint_scope("https://example.test/v1"), protocol, model, off, on)


def response(**changes: object) -> StreamResult:
    base = StreamResult(
        status="ok", first_byte_ms=1.0, ttft_ms=2.0, total_ms=3.0,
        tokens=1, tps=1.0, decode_tps=1.0, gaps_ms=[], gap_p50_ms=None,
        gap_p95_ms=None, gap_max_ms=None, content="42", reasoning="",
        finish_reason="stop", http_status=200, error=None,
        reasoning_tokens=0, stream_complete=True,
    )
    return replace(base, **changes)


def target(model: str = "model-a", protocol: str = CHAT_COMPLETIONS) -> ReasoningTarget:
    result = resolve_reasoning_target(DiscoveredModel(model), None, protocol=protocol)
    assert result.target is not None
    return result.target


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
                        actual = validate_reasoning_controls(json.dumps(off), json.dumps(on), protocol=protocol)
                        self.assertEqual(actual, (encoded(off), encoded(on)))

    def test_rejects_unsafe_or_ambiguous_controls(self) -> None:
        valid_off, valid_on = reasoning_preset_controls("Reasoning effort", protocol=CHAT_COMPLETIONS)
        invalid = [
            "", "{}", "[]", "null", "false", '{"reasoning":{"effort":"low"}}',
            '{"reasoning":{"effort":"minimal"}}', '{"reasoning":{"enabled":false,"effort":"none"}}',
            '{"reasoning":{"effort":"none","budget_tokens":1024}}',
            '{"reasoning":{"effort":"none","effort":"none"}}', '{"reasoning":{"enabled":NaN}}',
            '{"thinking":{"type":"disabled","budget_tokens":1}}',
            '{"enable_thinking":0}', '{"chat_template_kwargs":{"enable_thinking":false,"thinking":false}}',
        ]
        for off in invalid:
            with self.subTest(off=off), self.assertRaisesRegex(ValueError, "Off controls"):
                validate_reasoning_controls(off, valid_on, protocol=CHAT_COMPLETIONS)
        for on in ('{"reasoning":{"effort":"none"}}', '{"reasoning":{"enabled":1}}', '{"enable_thinking":true}', '{"reasoning":{"enabled":true}}'):
            with self.subTest(on=on), self.assertRaisesRegex(ValueError, "On controls"):
                validate_reasoning_controls(valid_off, on, protocol=CHAT_COMPLETIONS)
        with self.assertRaisesRegex(ValueError, "toggle key"):
            validate_reasoning_controls('{"chat_template_kwargs":{"thinking":false}}', '{"chat_template_kwargs":{"enable_thinking":true}}', protocol=CHAT_COMPLETIONS)

    def test_presets_are_exact_valid_controls(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for preset in reasoning_presets(protocol):
                if preset == "Advanced JSON":
                    continue
                for effort in POSITIVE_EFFORTS:
                    off, on = reasoning_preset_controls(preset, protocol=protocol, effort=effort)
                    self.assertEqual(validate_reasoning_controls(off, on, protocol=protocol), (off, on))
                    self.assertNotEqual(matching_reasoning_preset(off, on, protocol=protocol), "Advanced JSON")
        self.assertNotIn("Thinking type", reasoning_presets(RESPONSES))
        self.assertEqual(json.loads(reasoning_preset_controls("OpenAI effort", protocol=CHAT_COMPLETIONS)[0]), {"reasoning_effort": "none"})
        self.assertEqual(json.loads(reasoning_preset_controls("OpenAI effort", protocol=RESPONSES)[0]), {"reasoning": {"effort": "none"}})


class CatalogTests(unittest.TestCase):
    def test_exact_ids_aliases_case_and_basename(self) -> None:
        cases = {
            "gpt-5.1": "gpt-5.1",
            " GPT-5.1-2025-11-13 ": "gpt-5.1",
            "openai/gpt-5.2": "gpt-5.2",
            "deepseek-v4-flash": "deepseek-flash",
            "kimi-k2.7-code-highspeed": "kimi-k2.7-code-highspeed",
            "kimi-k3.1-pro-highspeed": "kimi-k3.1-pro-highspeed",
        }
        for model_id, canonical in cases.items():
            with self.subTest(model_id=model_id):
                support = lookup_support(model_id)
                self.assertEqual((support.canonical_id, support.support), (canonical, "reasoning_only" if canonical.startswith("kimi-k") else "off_capable"))
                self.assertTrue(support.sources)
                self.assertTrue(all(revision == "2026-12-06" for _, revision in support.sources))
        for model_id in ("gpt-5", "gpt-5.10", "gpt", "qwen3.5-plus-preview", "openai/unknown"):
            with self.subTest(model_id=model_id):
                self.assertIsNone(lookup_support(model_id).canonical_id)
                self.assertEqual(lookup_support(model_id).support, "unknown")

    def test_catalog_pairs_are_valid_for_their_protocol(self) -> None:
        for model_id in (
            "gpt-5.1", "gpt-5.5", "qwen3-8b", "qwen3.5-plus", "qwen3.6-flash",
            "kimi-k2.6", "deepseek-flash", "deepseek-v4-pro", "glm-4.7", "glm-5.2",
            "gemini-2.5-flash", "gemini-2.5-flash-lite", "abliterated-model", "abliterated-model-large-flash",
        ):
            support = lookup_support(model_id)
            with self.subTest(model_id=model_id, protocol=CHAT_COMPLETIONS):
                self.assertIsNotNone(support.chat_pair)
                assert support.chat_pair is not None
                self.assertEqual(
                    validate_reasoning_controls(*support.chat_pair, protocol=CHAT_COMPLETIONS),
                    support.chat_pair,
                )
            if support.responses_pair is not None:
                with self.subTest(model_id=model_id, protocol=RESPONSES):
                    self.assertEqual(
                        validate_reasoning_controls(*support.responses_pair, protocol=RESPONSES),
                        support.responses_pair,
                    )

    def test_reasoning_only_partial_and_exclusions(self) -> None:
        for model_id, status in (
            ("glm-5.4", "catalog_reasoning_only"),
            ("kimi-k3", "catalog_reasoning_only"),
            ("abliterated-model-large-v2", "catalog_reasoning_only"),
            ("claude-opus-5", "catalog_partial"),
            ("claude-haiku-5-5", "catalog_partial"),
        ):
            with self.subTest(model_id=model_id):
                result = resolve_reasoning_target(DiscoveredModel(model_id), None, protocol=CHAT_COMPLETIONS)
                self.assertEqual(result.status, status)
                self.assertIsNotNone(result.target)
                assert result.target is not None
                self.assertEqual(result.target.control_origin, "generic")
        for model_id in ("claude-sonnet-5-5", "claude-opus-5-5", "gemini-2.5-pro", "gemini-3-flash-preview", "qwen3-235b-a22b-thinking-2507"):
            with self.subTest(model_id=model_id):
                self.assertIsNone(lookup_support(model_id).canonical_id)

    def test_claude_advisory_off_has_no_invented_pair(self) -> None:
        for model_id in ("claude-opus-4-8", "claude-sonnet-4-6", "claude-3-7-sonnet-20250219"):
            with self.subTest(model_id=model_id):
                result = resolve_reasoning_target(DiscoveredModel(model_id), None, protocol=CHAT_COMPLETIONS)
                self.assertEqual((result.status, result.reason), ("catalog_off", "Catalog: reasoning can be off"))
                assert result.target is not None
                self.assertEqual(result.target.control_origin, "generic")
                self.assertEqual(result.target.support, "off_capable")
                self.assertIn("adaptive", result.target.conditions)
                self.assertIsNone(lookup_support(model_id).chat_pair)
                self.assertIsNone(lookup_support(model_id).responses_pair)
                self.assertEqual(
                    (result.target.off_json, result.target.on_json),
                    reasoning_preset_controls("OpenAI effort", protocol=CHAT_COMPLETIONS),
                )
                with self.assertRaises(ValueError):
                    validate_reasoning_controls(
                        encoded({"thinking": {"type": "disabled"}}),
                        encoded({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
                        protocol=CHAT_COMPLETIONS,
                    )

    def test_claude_uses_metadata_when_catalog_has_no_pair(self) -> None:
        result = resolve_reasoning_target(discovered({"mandatory": False}, model="claude-opus-4-8"), None, protocol=CHAT_COMPLETIONS)
        assert result.target is not None
        self.assertEqual((result.status, result.target.control_origin), ("catalog_off", "metadata"))
        self.assertEqual(json.loads(result.target.off_json), {"reasoning": {"enabled": False}})
        self.assertEqual(json.loads(result.target.on_json), {"reasoning": {"enabled": True}})
        self.assertEqual(
            (result.target.canonical_id, result.target.support, result.target.catalog_revision),
            ("claude-opus-4-8", "off_capable", CATALOG_REVISION),
        )
        self.assertIn("adaptive", result.target.conditions)
        self.assertTrue(result.target.sources)


class ResolutionTests(unittest.TestCase):
    def test_override_precedence_catalog_provenance_and_invalid_block(self) -> None:
        saved = override(model="gpt-5.1")
        result = resolve_reasoning_target(discovered({"mandatory": True}, model="gpt-5.1"), saved, protocol=CHAT_COMPLETIONS)
        self.assertEqual(result.status, "catalog_off")
        assert result.target is not None
        self.assertEqual((result.target.control_origin, result.target.canonical_id), ("override", "gpt-5.1"))
        self.assertEqual((result.target.off_json, result.target.on_json), (saved.off_json, saved.on_json))
        self.assertEqual(result.target.catalog_revision, CATALOG_REVISION)
        invalid = replace(saved, off_json='{"reasoning":{"effort":"low"}}')
        blocked = resolve_reasoning_target(discovered(model="gpt-5.1"), invalid, protocol=CHAT_COMPLETIONS)
        self.assertEqual((blocked.status, blocked.reason, blocked.target), ("invalid", "Invalid reasoning controls", None))

    def test_catalog_pair_beats_metadata_for_both_protocols(self) -> None:
        for protocol, expected in (
            (CHAT_COMPLETIONS, {"reasoning_effort": "none"}),
            (RESPONSES, {"reasoning": {"effort": "none"}}),
        ):
            with self.subTest(protocol=protocol):
                result = resolve_reasoning_target(discovered({"mandatory": True}, model="gpt-5.1"), None, protocol=protocol)
                assert result.target is not None
                self.assertEqual((result.status, result.target.control_origin), ("catalog_off", "catalog"))
                self.assertEqual(json.loads(result.target.off_json), expected)
                self.assertEqual(result.target.metadata_disagreement, "Endpoint metadata does not advertise off capability")
                self.assertTrue(result.target.metadata_json)

    def test_metadata_then_generic_for_unknown_and_invalid_metadata(self) -> None:
        result = resolve_reasoning_target(discovered({"supported_efforts": ["none", "xhigh"]}), None, protocol=CHAT_COMPLETIONS)
        self.assertEqual(result.status, "unknown")
        assert result.target is not None
        self.assertEqual(result.target.control_origin, "metadata")
        self.assertEqual(json.loads(result.target.on_json), {"reasoning": {"effort": "xhigh"}})
        self.assertEqual(result.target.support, "unknown")
        generic = resolve_reasoning_target(discovered(), None, protocol=CHAT_COMPLETIONS)
        assert generic.target is not None
        self.assertEqual(generic.target.control_origin, "generic")
        invalid = resolve_reasoning_target(discovered({"invalid": True}), None, protocol=CHAT_COMPLETIONS)
        assert invalid.target is not None
        self.assertEqual(invalid.target.control_origin, "generic")
        self.assertIn("Invalid endpoint metadata", invalid.target.metadata_disagreement)

    def test_metadata_then_generic_in_responses(self) -> None:
        metadata = resolve_reasoning_target(
            discovered({"supported_efforts": ["none", "low", "high"]}), None, protocol=RESPONSES,
        )
        assert metadata.target is not None
        self.assertEqual(metadata.target.control_origin, "metadata")
        self.assertEqual(json.loads(metadata.target.off_json), {"reasoning": {"effort": "none"}})
        self.assertEqual(json.loads(metadata.target.on_json), {"reasoning": {"effort": "high"}})
        generic = resolve_reasoning_target(discovered({"mandatory": True}), None, protocol=RESPONSES)
        assert generic.target is not None
        self.assertEqual(generic.target.control_origin, "generic")
        self.assertEqual(json.loads(generic.target.on_json), {"reasoning": {"effort": "high"}})

    def test_override_is_protocol_scoped(self) -> None:
        saved = override()
        chat = resolve_reasoning_target(discovered(model="gpt-5.1"), saved, protocol=CHAT_COMPLETIONS)
        responses = resolve_reasoning_target(discovered(model="gpt-5.1"), None, protocol=RESPONSES)
        assert chat.target is not None and responses.target is not None
        self.assertEqual(chat.target.control_origin, "override")
        self.assertEqual(responses.target.control_origin, "catalog")
        self.assertIsNone(
            lookup_reasoning_override(
                [saved], profile_id=saved.profile_id, endpoint_scope=saved.endpoint_scope,
                protocol=RESPONSES, model=saved.model,
            )
        )

    def test_original_wire_id_is_preserved(self) -> None:
        result = resolve_reasoning_target(DiscoveredModel("OpenAI/GPT-5.1"), None, protocol=CHAT_COMPLETIONS)
        assert result.target is not None
        self.assertEqual((result.target.model, result.target.canonical_id), ("OpenAI/GPT-5.1", "gpt-5.1"))

    def test_scoped_override_lookup_and_duplicates(self) -> None:
        saved = override()
        scope = dict(profile_id=saved.profile_id, endpoint_scope=saved.endpoint_scope, protocol=saved.protocol, model=saved.model)
        self.assertEqual(lookup_reasoning_override([saved], **scope), saved)
        for duplicates in ([saved, saved],
                           [saved, replace(saved, off_json='{"thinking":{"type":"disabled"}}', on_json='{"thinking":{"type":"enabled"}}')]):
            duplicate = lookup_reasoning_override(duplicates, **scope)
            self.assertIsInstance(duplicate, ReasoningEligibility)
            self.assertEqual((duplicate.status, duplicate.reason), ("invalid", "Duplicate reasoning overrides"))
        for key in scope:
            self.assertIsNone(lookup_reasoning_override([saved], **{**scope, key: "other"}))
        self.assertEqual(endpoint_scope(" https://example.test/v1/// "), hashlib.sha256(b"https://example.test/v1").hexdigest())
        self.assertNotEqual(endpoint_scope("https://example.test/v1"), endpoint_scope("https://example.test/v2"))


class SummaryTests(unittest.TestCase):
    def variants(self, *models: str, count: int = 1) -> dict[str, tuple[ReasoningVariant, ...]]:
        names = models or ("model-a",)
        return {model: reasoning_variants(target(model), protocol=CHAT_COMPLETIONS)[:count] for model in names}

    def slots(self, off: StreamResult | None = None, on: StreamResult | None = None) -> list[ReasoningAttempt]:
        return [
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=index, mode=mode, result=off if mode == "off" and off is not None else on if mode == "on" and on is not None else response())
            for index in (1, 2, 3)
            for mode in ("off", "on")
        ]

    def test_two_direction_findings_and_missing_telemetry(self) -> None:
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
            response(status="error", error="transport"), response(status="cancelled"), response(status="timeout"),
            response(http_status=500), response(finish_reason=None),
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                slots = self.slots()
                slots[0] = replace(slots[0], result=sample)
                summary = summarize_reasoning(slots, self.variants())[0]
                self.assertEqual(summary.off_status, "Inconclusive")

    def test_rejection_and_positive_evidence(self) -> None:
        rejected = response(status="http_error", http_status=422)
        self.assertEqual(classify_reasoning_acceptance(rejected), "Rejected")
        self.assertEqual(classify_reasoning_result(rejected), "rejected")
        summary = summarize_reasoning(self.slots(rejected, response(reasoning_tokens=4)), self.variants())[0]
        self.assertEqual(
            (summary.off_acceptance, summary.on_acceptance, summary.off_status, summary.on_status, summary.attempted, summary.resolved),
            ("Rejected", "Accepted", "Request rejected", "Reasoning observed", 6, 6),
        )
        positive = [
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="off", result=response(reasoning_tokens=1)),
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=2, mode="off", result=response(status="error", http_status=500)),
            ReasoningAttempt(model="model-a", variant_index=0, prompt_index=1, mode="on", result=response(reasoning_tokens=1)),
        ]
        self.assertEqual(summarize_reasoning(positive, self.variants())[0].off_status, "Reasoning observed despite off")
        self.assertEqual(summarize_reasoning(positive, self.variants())[0].on_status, "Reasoning observed")

    def test_variant_isolation_and_mapping_order(self) -> None:
        variants_by_model = {
            "model-b": reasoning_variants(target("model-b"), protocol=CHAT_COMPLETIONS)[:2],
            "model-a": reasoning_variants(target("model-a"), protocol=CHAT_COMPLETIONS)[:3],
        }
        attempts = [
            *self.slots(),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=1, mode="off", result=response()),
            ReasoningAttempt(model="model-a", variant_index=1, prompt_index=1, mode="on", result=response(status="http_error", http_status=422)),
            ReasoningAttempt(model="model-a", variant_index=9, prompt_index=1, mode="off", result=response(reasoning_tokens=5)),
            ReasoningAttempt(model="model-b", variant_index=0, prompt_index=1, mode="off", result=response(reasoning_tokens=3)),
            ReasoningAttempt(model="model-b", variant_index=0, prompt_index=1, mode="on", result=response()),
            ReasoningAttempt(model="unknown", variant_index=0, prompt_index=1, mode="off", result=response(reasoning_tokens=9)),
        ]
        summaries = summarize_reasoning(attempts, variants_by_model)
        self.assertEqual([(item.model, item.variant_index) for item in summaries], [("model-b", 0), ("model-b", 1), ("model-a", 0), ("model-a", 1), ("model-a", 2)])
        self.assertEqual((summaries[3].off_acceptance, summaries[3].on_acceptance, summaries[3].off_status, summaries[3].on_status), ("Accepted", "Rejected", "Inconclusive", "Request rejected"))
        self.assertEqual((summaries[4].attempted, summaries[4].resolved), (0, 0))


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
        run_targets = [target(protocol=self.config.protocol)] if targets is None else targets
        self._active_targets = {item.model: item for item in run_targets}
        self._active_probe = None
        sink = self.events.append if emit is None else emit

        def capture_emit(event: ReasoningProgress) -> None:
            if event.kind == "probe_started":
                self._active_probe = (event.model, event.variant_index, event.prompt_index, event.mode)
            sink(event)

        with patch("llm_model_tester.reasoning.measure_stream", side_effect=self.measure):
            run_reasoning_queue(
                self.client, run_targets, base_url="https://example.test/v1", api_key="active-key",
                config=self.config, emit=capture_emit, stop=self.stop,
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
                self.config = ReasoningConfig(max_tokens=123, timeout_s=23.0, protocol=protocol, sweep=sweep)
                run_targets = [target("model-a", protocol=protocol), target("model-b", protocol=protocol)]
                self.queue(run_targets)
                expected = [
                    (model, variant_index, index, mode)
                    for model in ("model-a", "model-b")
                    for variant_index in range(expected_count)
                    for index in (1, 2, 3)
                    for mode in ("off", "on")
                ]
                self.assertEqual(self.calls, expected)
                self.assertEqual([event.completed for event in self.events if event.kind == "probe_finished"], list(range(1, expected_count * 12 + 1)))
                self.assertEqual((self.events[-1].kind, self.events[-1].reason, self.events[-1].completed, self.events[-1].total), ("queue_done", "completed", expected_count * 12, expected_count * 12))
                self.assertEqual([attempt.skip_reason for attempt in self.attempts()], [""] * (expected_count * 12))

    def test_every_http_failure_continues(self) -> None:
        for protocol in (CHAT_COMPLETIONS, RESPONSES):
            for code in (400, 401, 403, 404, 408, 422, 429, 500):
                with self.subTest(protocol=protocol, code=code):
                    self.events.clear()
                    self.calls.clear()
                    self.config = ReasoningConfig(protocol=protocol, sweep=False)
                    self.respond = lambda model, variant_index, index, mode, code=code: response(status="http_error", http_status=code)
                    self.queue()
                    self.assertEqual(len(self.calls), 6)
                    self.assertEqual([attempt.result.http_status for attempt in self.attempts()], [code] * 6)
                    self.assertEqual((self.events[-1].reason, self.events[-1].completed), ("completed", 6))
            for status in ("timeout", "error"):
                with self.subTest(protocol=protocol, status=status):
                    self.events.clear()
                    self.calls.clear()
                    self.config = ReasoningConfig(protocol=protocol, sweep=False)
                    self.respond = lambda model, variant_index, index, mode, status=status: response(status=status, stream_complete=False, http_status=None)
                    self.queue()
                    self.assertEqual(len(self.calls), 6)
                    self.assertEqual((self.events[-1].reason, self.events[-1].completed), ("completed", 6))

        self.events.clear()
        self.calls.clear()
        self.config = ReasoningConfig(sweep=True)
        self.respond = lambda model, variant_index, index, mode: response(status="http_error", http_status=401)
        self.queue([target(), target("model-b")])
        self.assertEqual(len(self.calls), 84)
        self.assertEqual((self.events[-1].reason, self.events[-1].completed, self.events[-1].total), ("completed", 84, 84))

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

    def test_cancelled_result_stops_and_redacts(self) -> None:
        partial = response(status="cancelled", reasoning_tokens=7, stream_complete=False, content="active-key", reasoning="active-key", error="active-key")
        self.respond = lambda model, variant_index, index, mode: partial
        self.queue()
        self.assertEqual((self.events[-1].completed, self.events[-1].total, self.events[-1].reason), (1, 42, "stopped"))
        attempt = self.attempts()[0]
        assert attempt.result is not None
        for text in (attempt.result.content, attempt.result.reasoning, attempt.result.error):
            self.assertNotIn("active-key", text)
            self.assertIn("[REDACTED]", text)
        self.assertEqual(partial.content, "active-key")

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
            body = json.loads(request.content)
            captured_bodies.append(body)
            if body.get("reasoning_effort") == "none":
                return httpx.Response(422, headers={"content-type": "application/json"}, stream=_Chunks([b'{"error":"Unsupported reasoning_effort"}']))
            if "reasoning" in body:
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
            return sse([_event({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}), b"data: [DONE]\n\n"])

        events: list[ReasoningProgress] = []
        with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
            run_reasoning_queue(
                client, [target()], base_url="https://example.test/v1", api_key="active-key",
                config=ReasoningConfig(), emit=events.append, stop=self.stop,
            )
        self.assertEqual(events[-1], ReasoningProgress(kind="queue_done", completed=42, total=42, reason="completed"))
        self.assertEqual(len(captured_bodies), 42)
        self.assertTrue(all(body["stream"] is True and body["stream_options"] == {"include_usage": True} for body in captured_bodies))
        attempts = [event.attempt for event in events if event.attempt is not None]
        self.assertEqual(len(attempts), 42)
        self.assertTrue(all(attempt.result is not None and attempt.skip_reason == "" for attempt in attempts))


if __name__ == "__main__":
    unittest.main()
