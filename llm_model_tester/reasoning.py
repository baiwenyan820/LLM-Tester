from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import httpx

from .api import CHAT_COMPLETIONS, PROTOCOLS, RESPONSES, DiscoveredModel, StreamResult, measure_stream
from .reasoning_catalog import CATALOG_REVISION, CatalogSupport, lookup_support

POSITIVE_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
PROMPT_SUITE = "reasoning-controls-v1"
PROMPTS: tuple[str, ...] = (
    "Compute 739 * 863 + 587 * 419 - 268 * 347. Return only the integer.",
    "Five people A, B, C, D, and E occupy seats 1 through 5, one per seat. A is left of C. B is immediately right of D. E is not in an end seat. C is in seat 5. D is not in seat 1. List every valid left-to-right ordering, one per line, and nothing else.",
    "Find the minimum-cost path from S to T in this directed graph: S->A costs 4; S->B costs 2; B->A costs 1; A->C costs 5; B->C costs 8; B->D costs 10; C->D costs 2; D->T costs 3; C->T costs 6; A->T costs 15. Return only the total cost and the path.",
)


@dataclass(frozen=True)
class ReasoningOverride:
    profile_id: str
    endpoint_scope: str
    protocol: str
    model: str
    off_json: str
    on_json: str


@dataclass(frozen=True)
class ReasoningTarget:
    model: str
    off_json: str
    on_json: str
    catalog_revision: str = ""
    canonical_id: str | None = None
    support: str = "unknown"
    control_origin: str = "generic"
    conditions: str = ""
    sources: tuple[tuple[str, str], ...] = ()
    metadata_disagreement: str = ""
    metadata_json: str = ""


@dataclass(frozen=True)
class ReasoningEligibility:
    status: str
    reason: str
    target: ReasoningTarget | None = None


@dataclass(frozen=True)
class ReasoningVariant:
    off_json: str
    on_json: str


@dataclass(frozen=True)
class ReasoningConfig:
    max_tokens: int = 4096
    timeout_s: float = 120.0
    protocol: str = CHAT_COMPLETIONS
    sweep: bool = True


@dataclass(frozen=True)
class ReasoningAttempt:
    model: str
    variant_index: int
    prompt_index: int
    mode: str
    result: StreamResult | None = None
    skip_reason: str = ""


@dataclass(frozen=True)
class ReasoningProgress:
    kind: str
    model: str | None = None
    prompt_index: int | None = None
    mode: str | None = None
    completed: int = 0
    total: int = 0
    attempt: ReasoningAttempt | None = None
    reason: str = ""
    variant_index: int | None = None


@dataclass(frozen=True)
class ReasoningSummary:
    model: str
    variant_index: int
    off_acceptance: str
    on_acceptance: str
    off_status: str
    on_status: str
    attempted: int
    resolved: int


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _parse_object(text: str, field: str) -> dict[str, object]:
    if not isinstance(text, str):
        raise ValueError(f"{field}: enter a JSON object")
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{field}: invalid JSON ({exc})") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field}: enter a nonempty JSON object")
    return value


def validate_reasoning_controls(off_json: str, on_json: str, *, protocol: str) -> tuple[str, str]:
    if protocol not in PROTOCOLS:
        raise ValueError("Protocol: choose Chat Completions or Responses")
    fields = (_parse_object(off_json, "Off controls"), _parse_object(on_json, "On controls"))
    roots: list[str] = []
    toggles: list[str] = []
    for mode, value in zip(("Off", "On"), fields):
        if len(value) != 1:
            raise ValueError(f"{mode} controls: use exactly one reasoning control root")
        root = next(iter(value))
        setting = value[root]
        enabled = mode == "On"
        roots.append(root)
        if root not in ("reasoning_effort", "reasoning", "thinking", "enable_thinking", "chat_template_kwargs"):
            raise ValueError(f"{mode} controls: unsupported field {root}")
        if protocol == RESPONSES and root != "reasoning":
            raise ValueError(f"{mode} controls: {root} is only supported with Chat Completions")
        if root == "reasoning_effort":
            toggles.append("effort")
            valid = isinstance(setting, str) and (setting in POSITIVE_EFFORTS if enabled else setting == "none")
        elif root == "enable_thinking":
            toggles.append(root)
            valid = type(setting) is bool and setting is enabled
        elif not isinstance(setting, dict):
            valid = False
        elif root == "reasoning":
            if "enabled" in setting:
                toggles.append("enabled")
                valid = (
                    set(setting) <= ({"enabled", "effort"} if enabled else {"enabled"})
                    and type(setting["enabled"]) is bool and setting["enabled"] is enabled
                    and ("effort" not in setting or isinstance(setting["effort"], str) and setting["effort"] in POSITIVE_EFFORTS)
                )
            else:
                toggles.append("effort")
                effort = setting.get("effort")
                valid = set(setting) == {"effort"} and isinstance(effort, str) and (effort in POSITIVE_EFFORTS if enabled else effort == "none")
        elif root == "thinking":
            toggles.append("type")
            valid = setting == {"type": "enabled" if enabled else "disabled"}
        else:
            toggle = next(iter(setting), "")
            toggles.append(toggle)
            valid = len(setting) == 1 and toggle in ("enable_thinking", "thinking") and type(setting[toggle]) is bool and setting[toggle] is enabled
        if not valid:
            expected = "an explicit disabled/none control" if not enabled else "an enabled control or positive effort"
            raise ValueError(f"{mode} controls: {root} must contain only {expected}")
    if roots[0] != roots[1] or toggles[0] != toggles[1]:
        raise ValueError("On controls: use the same control root and toggle key as Off controls")
    return _canonical(fields[0]), _canonical(fields[1])


def endpoint_scope(base_url: str) -> str:
    return hashlib.sha256(base_url.strip().rstrip("/").encode("utf-8")).hexdigest()


def lookup_reasoning_override(
    overrides: Sequence[ReasoningOverride], *, profile_id: str, endpoint_scope: str,
    protocol: str, model: str,
) -> ReasoningOverride | ReasoningEligibility | None:
    matches = [
        override for override in overrides
        if (override.profile_id, override.endpoint_scope, override.protocol, override.model)
        == (profile_id, endpoint_scope, protocol, model)
    ]
    if len(matches) > 1:
        return ReasoningEligibility("invalid", "Duplicate reasoning overrides")
    return matches[0] if matches else None


def _metadata_claim(text: str) -> tuple[dict[str, object], bool]:
    try:
        claim = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, TypeError, RecursionError):
        return {"invalid": True}, True
    if not isinstance(claim, dict):
        return {"invalid": True}, True
    invalid = bool(claim.get("invalid")) or bool(set(claim) - {"supported_efforts", "default_effort", "default_enabled", "mandatory", "invalid"})
    for key, value in claim.items():
        if key == "supported_efforts":
            invalid |= value is not None and (not isinstance(value, list) or any(not isinstance(effort, str) for effort in value))
        elif key == "default_effort":
            invalid |= not isinstance(value, str)
        elif key in ("default_enabled", "mandatory"):
            invalid |= type(value) is not bool
    return claim, invalid


def _metadata_claims(model: DiscoveredModel) -> list[tuple[dict[str, object], bool]]:
    return [_metadata_claim(text) for text in dict.fromkeys(model.reasoning_claims)]


def _claim_advertises_off(claim: dict[str, object]) -> bool:
    if claim.get("mandatory") is True:
        return False
    return claim.get("mandatory") is False or (
        isinstance(claim.get("supported_efforts"), list) and "none" in claim["supported_efforts"]
    )


def _metadata_json(claims: Sequence[tuple[dict[str, object], bool]]) -> str:
    if not claims:
        return ""
    values = [claim for claim, _ in claims]
    return _canonical(values[0] if len(values) == 1 else values)


def _metadata_pair(
    claims: Sequence[tuple[dict[str, object], bool]], protocol: str,
) -> tuple[str, str] | None:
    if len(claims) != 1:
        return None
    claim, invalid = claims[0]
    if invalid or not _claim_advertises_off(claim):
        return None
    ladder = claim.get("supported_efforts")
    positives = [effort for effort in POSITIVE_EFFORTS if isinstance(ladder, list) and effort in ladder]
    effort = "high" if "high" in positives else positives[-1] if positives else None
    if isinstance(ladder, list) and "none" in ladder and effort is not None:
        off, on = {"effort": "none"}, {"effort": effort}
    else:
        off, on = {"enabled": False}, {"enabled": True}
        if effort is not None:
            on["effort"] = effort
    try:
        return validate_reasoning_controls(_canonical({"reasoning": off}), _canonical({"reasoning": on}), protocol=protocol)
    except ValueError:
        return None


def _generic_pair(protocol: str) -> tuple[str, str]:
    if protocol == RESPONSES:
        return validate_reasoning_controls(
            '{"reasoning":{"effort":"none"}}', '{"reasoning":{"effort":"high"}}', protocol=protocol,
        )
    return validate_reasoning_controls(
        '{"reasoning_effort":"none"}', '{"reasoning_effort":"high"}', protocol=protocol,
    )


def _classification(catalog: CatalogSupport) -> tuple[str, str]:
    if catalog.support == "off_capable":
        return "catalog_off", "Catalog: reasoning can be off"
    if catalog.support == "partial_off":
        return "catalog_partial", "Catalog: partial off support"
    if catalog.support == "reasoning_only":
        return "catalog_reasoning_only", "Catalog: reasoning-only model"
    return "unknown", "Unknown support - exploratory check"


def _metadata_disagreement(
    catalog: CatalogSupport, claims: Sequence[tuple[dict[str, object], bool]],
) -> str:
    if not claims:
        return ""
    if len(claims) > 1:
        return "Multiple distinct endpoint capability claims ignored"
    claim, invalid = claims[0]
    advertised = _claim_advertises_off(claim)
    if invalid:
        return "Invalid endpoint metadata ignored"
    if catalog.canonical_id is None:
        return ""
    if catalog.support in ("off_capable", "partial_off") and not advertised:
        return "Endpoint metadata does not advertise off capability"
    if catalog.support == "reasoning_only" and advertised:
        return "Endpoint metadata advertises off for a reasoning-only model"
    return ""


def resolve_reasoning_target(
    model: DiscoveredModel, override: ReasoningOverride | None, *, protocol: str,
) -> ReasoningEligibility:
    claims = _metadata_claims(model)
    catalog = lookup_support(model.id)
    disagreement = _metadata_disagreement(catalog, claims)
    metadata_json = _metadata_json(claims)
    status, reason = _classification(catalog)

    def target(off_json: str, on_json: str, origin: str) -> ReasoningTarget:
        return ReasoningTarget(
            model.id,
            off_json,
            on_json,
            CATALOG_REVISION,
            catalog.canonical_id,
            catalog.support if catalog.canonical_id is not None else "unknown",
            origin,
            catalog.conditions,
            catalog.sources,
            disagreement,
            metadata_json,
        )

    if override is not None:
        try:
            off_json, on_json = validate_reasoning_controls(override.off_json, override.on_json, protocol=protocol)
        except ValueError:
            return ReasoningEligibility("invalid", "Invalid reasoning controls")
        return ReasoningEligibility(status, "Saved reasoning override", target(off_json, on_json, "override"))

    pair = catalog.responses_pair if protocol == RESPONSES else catalog.chat_pair
    origin = "catalog"
    if pair is None:
        pair = _metadata_pair(claims, protocol)
        origin = "metadata"
    if pair is None:
        pair = _generic_pair(protocol)
        origin = "generic"
    return ReasoningEligibility(status, reason, target(pair[0], pair[1], origin))


def reasoning_presets(protocol: str) -> tuple[str, ...]:
    if protocol == RESPONSES:
        return ("OpenAI effort", "Reasoning effort", "Reasoning enabled", "Advanced JSON")
    if protocol == CHAT_COMPLETIONS:
        return ("OpenAI effort", "Reasoning effort", "Reasoning enabled", "Thinking type", "Template thinking", "Advanced JSON")
    raise ValueError("Protocol: choose Chat Completions or Responses")


def reasoning_preset_controls(preset: str, *, protocol: str, effort: str = "high") -> tuple[str, str]:
    if preset not in reasoning_presets(protocol) or preset == "Advanced JSON":
        raise ValueError("Preset: choose a protocol-compatible guided preset")
    if effort not in POSITIVE_EFFORTS:
        raise ValueError("On effort: choose a positive reasoning effort")
    if preset == "OpenAI effort" and protocol == CHAT_COMPLETIONS:
        off, on = {"reasoning_effort": "none"}, {"reasoning_effort": effort}
    elif preset in ("OpenAI effort", "Reasoning effort"):
        off, on = {"reasoning": {"effort": "none"}}, {"reasoning": {"effort": effort}}
    elif preset == "Reasoning enabled":
        off, on = {"reasoning": {"enabled": False}}, {"reasoning": {"enabled": True}}
    elif preset == "Thinking type":
        off, on = {"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}
    else:
        off, on = {"chat_template_kwargs": {"enable_thinking": False}}, {"chat_template_kwargs": {"enable_thinking": True}}
    return validate_reasoning_controls(_canonical(off), _canonical(on), protocol=protocol)


def matching_reasoning_preset(off_json: str, on_json: str, *, protocol: str) -> str:
    try:
        controls = validate_reasoning_controls(off_json, on_json, protocol=protocol)
    except ValueError:
        return "Advanced JSON"
    for preset in reasoning_presets(protocol):
        if preset != "Advanced JSON" and any(controls == reasoning_preset_controls(preset, protocol=protocol, effort=effort) for effort in POSITIVE_EFFORTS):
            return preset
    return "Advanced JSON"


def reasoning_variants(
    target: ReasoningTarget, *, protocol: str, sweep: bool = True,
) -> tuple[ReasoningVariant, ...]:
    off_json, on_json = validate_reasoning_controls(target.off_json, target.on_json, protocol=protocol)
    configured = ReasoningVariant(off_json=off_json, on_json=on_json)
    if not sweep:
        return (configured,)
    on_fields = json.loads(on_json)
    effort = on_fields.get("reasoning_effort")
    if isinstance(on_fields.get("reasoning"), dict):
        effort = on_fields["reasoning"].get("effort")
    positive = effort if isinstance(effort, str) and effort in POSITIVE_EFFORTS else "high"
    if protocol == RESPONSES:
        catalogue = (
            reasoning_preset_controls("Reasoning effort", protocol=protocol, effort=positive),
            reasoning_preset_controls("Reasoning enabled", protocol=protocol),
        )
    else:
        catalogue = (
            reasoning_preset_controls("OpenAI effort", protocol=protocol, effort=positive),
            reasoning_preset_controls("Reasoning effort", protocol=protocol, effort=positive),
            reasoning_preset_controls("Reasoning enabled", protocol=protocol),
            reasoning_preset_controls("Thinking type", protocol=protocol),
            validate_reasoning_controls(
                _canonical({"enable_thinking": False}),
                _canonical({"enable_thinking": True}),
                protocol=protocol,
            ),
            reasoning_preset_controls("Template thinking", protocol=protocol),
            validate_reasoning_controls(
                _canonical({"chat_template_kwargs": {"thinking": False}}),
                _canonical({"chat_template_kwargs": {"thinking": True}}),
                protocol=protocol,
            ),
        )
    return tuple(dict.fromkeys((configured, *(ReasoningVariant(off_json=off, on_json=on) for off, on in catalogue))))


def classify_reasoning_acceptance(result: StreamResult) -> str:
    if result.http_status == 200:
        return "Accepted"
    if result.http_status in (400, 422):
        return "Rejected"
    return "Unknown"


def classify_reasoning_result(result: StreamResult) -> str:
    if result.http_status == 200:
        if (type(result.reasoning_tokens) is int and result.reasoning_tokens > 0) or result.reasoning.strip() or result.reasoning_signals:
            return "observed"
        if (
            result.status == "ok" and result.stream_complete and result.finish_reason == "stop"
            and result.content.strip() and not result.refused
            and type(result.reasoning_tokens) is int and result.reasoning_tokens == 0
        ):
            return "zero"
    if result.http_status in (400, 422):
        return "rejected"
    return "unknown"


def _redact_result(result: StreamResult, api_key: str) -> StreamResult:
    if not api_key or not any(api_key in text for text in (result.error, result.content, result.reasoning) if text is not None):
        return result
    return replace(
        result,
        error=result.error.replace(api_key, "[REDACTED]") if result.error is not None else None,
        content=result.content.replace(api_key, "[REDACTED]"),
        reasoning=result.reasoning.replace(api_key, "[REDACTED]"),
    )


def run_reasoning_queue(
    client: httpx.Client, targets: Sequence[ReasoningTarget], *, base_url: str, api_key: str,
    config: ReasoningConfig, emit: Callable[[ReasoningProgress], None], stop: threading.Event,
) -> None:
    # Validate and enumerate the entire frozen selection before any model can receive traffic.
    variants_by_target = [
        reasoning_variants(target, protocol=config.protocol, sweep=config.sweep)
        for target in targets
    ]
    total = sum(len(variants) * len(PROMPTS) * 2 for variants in variants_by_target)
    completed = 0

    def done(reason: str) -> None:
        emit(ReasoningProgress(kind="queue_done", completed=completed, total=total, reason=reason))

    for target, variants in zip(targets, variants_by_target):
        if stop.is_set():
            done("stopped")
            return
        emit(ReasoningProgress(kind="model_started", model=target.model, completed=completed, total=total))
        for variant_index, variant in enumerate(variants):
            pair = (json.loads(variant.off_json), json.loads(variant.on_json))
            for prompt_index, prompt in enumerate(PROMPTS, 1):
                for mode, fields in zip(("off", "on"), pair):
                    if stop.is_set():
                        done("stopped")
                        return
                    emit(
                        ReasoningProgress(
                            kind="probe_started",
                            model=target.model,
                            prompt_index=prompt_index,
                            mode=mode,
                            completed=completed,
                            total=total,
                            variant_index=variant_index,
                        )
                    )
                    if stop.is_set():
                        done("stopped")
                        return
                    result = measure_stream(
                        client, base_url=base_url, api_key=api_key, model=target.model,
                        protocol=config.protocol, prompt=prompt, max_tokens=config.max_tokens,
                        request_usage=True, stall_timeout_s=config.timeout_s, max_duration_s=config.timeout_s,
                        should_stop=stop.is_set, reasoning_fields=fields,
                    )
                    attempt = ReasoningAttempt(
                        model=target.model,
                        variant_index=variant_index,
                        prompt_index=prompt_index,
                        mode=mode,
                        result=_redact_result(result, api_key),
                    )
                    completed += 1
                    emit(
                        ReasoningProgress(
                            kind="probe_finished",
                            model=target.model,
                            prompt_index=prompt_index,
                            mode=mode,
                            completed=completed,
                            total=total,
                            attempt=attempt,
                            variant_index=variant_index,
                        )
                    )
                    if stop.is_set() or (attempt.result is not None and attempt.result.status == "cancelled"):
                        done("stopped")
                        return
    done("stopped" if stop.is_set() else "completed")


def summarize_reasoning(
    attempts: Sequence[ReasoningAttempt],
    variants_by_model: Mapping[str, Sequence[ReasoningVariant]],
) -> list[ReasoningSummary]:
    grouped: dict[tuple[str, int], list[ReasoningAttempt]] = {
        (model, variant_index): []
        for model, variants in variants_by_model.items()
        for variant_index in range(len(variants))
    }
    for attempt in attempts:
        key = (attempt.model, attempt.variant_index)
        if key in grouped:
            grouped[key].append(attempt)
    summaries: list[ReasoningSummary] = []
    for (model, variant_index), records in grouped.items():
        acceptances: list[str] = []
        statuses: list[str] = []
        for mode in ("off", "on"):
            direction = [attempt for attempt in records if attempt.mode == mode]
            dir_acceptances = {
                classify_reasoning_acceptance(attempt.result)
                for attempt in direction
                if attempt.result is not None
            }
            if "Accepted" in dir_acceptances and "Rejected" in dir_acceptances:
                acceptance = "Mixed"
            elif "Accepted" in dir_acceptances:
                acceptance = "Accepted"
            elif "Rejected" in dir_acceptances:
                acceptance = "Rejected"
            else:
                acceptance = "Unknown"
            acceptances.append(acceptance)
            evidence = [
                classify_reasoning_result(attempt.result)
                for attempt in direction
                if attempt.result is not None
            ]
            if "observed" in evidence:
                status = "Reasoning observed despite off" if mode == "off" else "Reasoning observed"
            elif "rejected" in evidence:
                status = "Request rejected"
            elif all(
                any(
                    attempt.prompt_index == index
                    and attempt.result is not None
                    and classify_reasoning_result(attempt.result) == "zero"
                    for attempt in direction
                )
                for index in range(1, len(PROMPTS) + 1)
            ):
                status = "Off observed" if mode == "off" else "Enabled reasoning not observed"
            else:
                status = "Inconclusive"
            statuses.append(status)
        attempted = sum(attempt.result is not None for attempt in records)
        resolved = sum(attempt.result is not None for attempt in records)
        summaries.append(
            ReasoningSummary(
                model=model,
                variant_index=variant_index,
                off_acceptance=acceptances[0],
                on_acceptance=acceptances[1],
                off_status=statuses[0],
                on_status=statuses[1],
                attempted=attempted,
                resolved=resolved,
            )
        )
    return summaries
