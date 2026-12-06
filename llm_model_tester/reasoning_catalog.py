"""Frozen, source-backed reasoning-control support for exact model IDs.

Snapshot date: 2026-12-06. Availability is separate from capability: a listed
model may be deprecated or routed differently by a gateway. Matching is exact
after trim/casefold and one slash-basename fallback; there is no family or
substring inference. Records are advisory; runtime findings remain authoritative.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType

CATALOG_REVISION = "2026-12-06"
_RETRIEVED = "2026-12-06"


@dataclass(frozen=True)
class CatalogSupport:
    canonical_id: str | None
    support: str
    chat_pair: tuple[str, str] | None
    responses_pair: tuple[str, str] | None
    conditions: str
    sources: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Record:
    canonical_id: str
    aliases: tuple[str, ...]
    support: str
    chat_pair: tuple[str, str] | None
    responses_pair: tuple[str, str] | None
    conditions: str
    sources: tuple[tuple[str, str], ...]


def _pair(off: dict[str, object], on: dict[str, object]) -> tuple[str, str]:
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return canonical(off), canonical(on)


def _record(
    canonical_id: str,
    support: str,
    conditions: str,
    sources: tuple[str, ...],
    *,
    aliases: tuple[str, ...] = (),
    chat_pair: tuple[str, str] | None = None,
    responses_pair: tuple[str, str] | None = None,
) -> _Record:
    return _Record(
        canonical_id,
        aliases,
        support,
        chat_pair,
        responses_pair,
        conditions,
        tuple((url, _RETRIEVED) for url in sources),
    )


_OPENAI_GUIDE = "https://platform.openai.com/docs/guides/reasoning"
_OPENAI_MODELS = "https://developers.openai.com/api/docs/models"


def _openai(model_id: str, snapshot: str, conditions: str) -> _Record:
    return _record(
        model_id,
        "off_capable",
        conditions,
        (f"{_OPENAI_MODELS}/{model_id}.md", _OPENAI_GUIDE),
        aliases=(snapshot,),
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    )


_OPENAI = (
    _openai("gpt-5.1", "gpt-5.1-2025-11-13", "Deprecated. Effort: none (default), low, medium, high."),
    _openai("gpt-5.2", "gpt-5.2-2025-12-11", "Effort: none, low, medium, high, xhigh."),
    _openai("gpt-5.4", "gpt-5.4-2026-03-05", "Effort: none (default), low, medium, high."),
    _openai("gpt-5.5", "gpt-5.5-2026-04-23", "Effort: none, low, medium (default), high, xhigh; max is not accepted."),
)

_CLAUDE_CONDITIONS = (
    "Off: thinking.type=disabled. On is provider-specific: adaptive on 4.6+, or extended "
    "enabled+budget_tokens on 4.6 and earlier (deprecated on 4.6, rejected on 4.7+)."
)
_CLAUDE_SOURCES = (
    "https://platform.claude.com/docs/en/build-with-claude/thinking.md",
    "https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting.md",
    "https://platform.claude.com/docs/en/build-with-claude/extended-thinking.md",
    "https://platform.claude.com/docs/en/about-claude/model-deprecations.md",
)
_CLAUDE = (
    _record("claude-3-7-sonnet-20250219", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-opus-4-20250514", "off_capable", _CLAUDE_CONDITIONS + " Retired on the Claude API.", _CLAUDE_SOURCES),
    _record("claude-sonnet-4-20250514", "off_capable", _CLAUDE_CONDITIONS + " Retired on the Claude API.", _CLAUDE_SOURCES),
    _record("claude-opus-4-1-20250805", "off_capable", _CLAUDE_CONDITIONS + " Retired on the Claude API.", _CLAUDE_SOURCES),
    _record("claude-opus-4-5-20251101", "off_capable", _CLAUDE_CONDITIONS + " Deprecated.", _CLAUDE_SOURCES, aliases=("claude-opus-4-5",)),
    _record("claude-sonnet-4-5-20250929", "off_capable", _CLAUDE_CONDITIONS + " Retired on the Claude API.", _CLAUDE_SOURCES, aliases=("claude-sonnet-4-5",)),
    _record("claude-haiku-4-5-20251001", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-opus-4-6", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-sonnet-4-6", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-opus-4-7", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-opus-4-8", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-sonnet-5", "off_capable", _CLAUDE_CONDITIONS, _CLAUDE_SOURCES),
    _record("claude-opus-5", "partial_off", _CLAUDE_CONDITIONS + " Disabled only at effort low/medium/high; xhigh/max require thinking on.", _CLAUDE_SOURCES),
    _record("claude-haiku-5-5", "partial_off", _CLAUDE_CONDITIONS + " Disabled only at effort low/medium/high; xhigh/max require thinking on.", _CLAUDE_SOURCES),
)

_QWEN_CONDITIONS = (
    "Hybrid model: thinking is on by default. Disable with top-level "
    "enable_thinking=false; vLLM-style APIs use chat_template_kwargs.enable_thinking."
)
_QWEN_SOURCE = "https://qwen.ai/blog?id=qwen3"
_QWEN_OLD = tuple(
    _record(
        identifier,
        "off_capable",
        _QWEN_CONDITIONS,
        (_QWEN_SOURCE,),
        chat_pair=_pair({"enable_thinking": False}, {"enable_thinking": True}),
    )
    for identifier in (
        "qwen3-235b-a22b",
        "qwen3-30b-a3b",
        "qwen3-32b",
        "qwen3-14b",
        "qwen3-8b",
        "qwen3-4b",
        "qwen3-1.7b",
        "qwen3-0.6b",
    )
)
_QWEN_STUDIO = "https://www.alibabacloud.com/help/en/model-studio/text-generation-model"
_QWEN_NEW = tuple(
    _record(
        identifier,
        "off_capable",
        _QWEN_CONDITIONS,
        (_QWEN_STUDIO,) + sources,
        chat_pair=_pair({"enable_thinking": False}, {"enable_thinking": True}),
    )
    for identifier, sources in (
        ("qwen3.5-plus", ()),
        ("qwen3.5-flash", ()),
        ("qwen3.5-397b-a17b", ("https://huggingface.co/Qwen/Qwen3.5-397B-A17B",)),
        ("qwen3.5-122b-a10b", ("https://huggingface.co/Qwen/Qwen3.5-122B-A10B",)),
        ("qwen3.5-27b", ("https://huggingface.co/Qwen/Qwen3.5-27B",)),
        ("qwen3.5-35b-a3b", ("https://huggingface.co/Qwen/Qwen3.5-35B-A3B",)),
        ("qwen3.5-9b", ("https://huggingface.co/Qwen/Qwen3.5-9B",)),
        ("qwen3.5-4b", ("https://huggingface.co/Qwen/Qwen3.5-4B",)),
        ("qwen3.5-2b", ("https://huggingface.co/Qwen/Qwen3.5-2B",)),
        ("qwen3.5-0.8b", ("https://huggingface.co/Qwen/Qwen3.5-0.8B",)),
        ("qwen3.6-plus", ("https://www.alibabacloud.com/blog/603063",)),
        ("qwen3.6-flash", ("https://www.alibabacloud.com/blog/603063",)),
        ("qwen3.6-27b", ("https://huggingface.co/Qwen/Qwen3.6-27B",)),
        ("qwen3.6-35b-a3b", ("https://huggingface.co/Qwen/Qwen3.6-35B-A3B",)),
    )
)

_KIMI = (
    _record(
        "kimi-k2.6",
        "off_capable",
        "Thinking on by default; disable with thinking.type=disabled. Deprecated; retirement expected late December 2026.",
        (
            "https://platform.kimi.ai/docs/api/models-overview.md",
            "https://platform.kimi.ai/docs/models.md",
        ),
        chat_pair=_pair({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
    ),
    _record(
        "kimi-k2.7-code",
        "reasoning_only",
        "Thinking always on; thinking.type cannot be disabled.",
        ("https://platform.kimi.ai/docs/api/models-overview.md", "https://platform.kimi.ai/docs/models.md"),
    ),
    _record(
        "kimi-k2.7-code-highspeed",
        "reasoning_only",
        "Thinking always on; thinking.type cannot be disabled.",
        ("https://platform.kimi.ai/docs/api/models-overview.md", "https://platform.kimi.ai/docs/models.md"),
    ),
    _record(
        "kimi-k3",
        "reasoning_only",
        "Thinking always on; reasoning_effort low/high/max, default max.",
        ("https://platform.kimi.ai/docs/guide/use-thinking-models.md", "https://platform.kimi.ai/docs/models.md"),
    ),
    _record(
        "kimi-k3.1-pro",
        "reasoning_only",
        "Thinking always on; reasoning_effort low/high/max, default max.",
        ("https://platform.kimi.ai/docs/guide/use-thinking-models.md", "https://platform.kimi.ai/docs/models.md"),
    ),
    _record(
        "kimi-k3.1-pro-highspeed",
        "reasoning_only",
        "Thinking always on; reasoning_effort low/high/max, default max.",
        ("https://platform.kimi.ai/docs/guide/use-thinking-models.md", "https://platform.kimi.ai/docs/models.md"),
    ),
)

_DEEPSEEK = (
    _record(
        "deepseek-flash",
        "off_capable",
        "Hybrid, thinking on by default. Chat Completions uses thinking.type; Responses uses reasoning.effort. Legacy deepseek-v4-flash names are accepted and served by DeepSeek-V4.1-Flash-1017.",
        (
            "https://api-docs.deepseek.com/quick_start/pricing/",
            "https://api-docs.deepseek.com/guides/thinking_mode/",
        ),
        aliases=("deepseek-v4-flash", "deepseek-v4-flash-vision-exp"),
        chat_pair=_pair({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    ),
    _record(
        "deepseek-v4-pro",
        "off_capable",
        "Hybrid, thinking on by default. Chat Completions uses thinking.type; Responses uses reasoning.effort none/low/high/max.",
        (
            "https://api-docs.deepseek.com/quick_start/pricing/",
            "https://api-docs.deepseek.com/guides/thinking_mode/",
        ),
        chat_pair=_pair({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    ),
)

_GLM_SOURCE = "https://docs.z.ai/guides/capabilities/thinking-mode.md"
_GLM = (
    _record(
        "glm-4.7",
        "off_capable",
        "Thinking on by default; disable with thinking.type=disabled. Coding Plan keys may route separately.",
        (_GLM_SOURCE, "https://docs.z.ai/guides/llm/glm-4.7.md"),
        chat_pair=_pair({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
    ),
    _record(
        "glm-5.2",
        "off_capable",
        "Thinking on by default; disable with thinking.type=disabled. Coding Plan keys may route separately.",
        (_GLM_SOURCE, "https://docs.z.ai/guides/llm/glm-5.2.md"),
        chat_pair=_pair({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}),
    ),
    _record(
        "glm-5.3",
        "reasoning_only",
        "Forced thinking; thinking.type only supports enabled.",
        (_GLM_SOURCE, "https://docs.z.ai/guides/llm/glm-5.4.md"),
    ),
    _record(
        "glm-5.4",
        "reasoning_only",
        "Forced thinking; thinking.type only supports enabled.",
        (_GLM_SOURCE, "https://docs.z.ai/guides/llm/glm-5.4.md"),
    ),
)

_GEMINI_SOURCES = (
    "https://aistudio.google.com/docs/openai",
    "https://aistudio.google.com/docs/models",
)
_GEMINI = (
    _record(
        "gemini-2.5-flash",
        "off_capable",
        "Legacy 2.5 model: reasoning_effort=none disables thinking. Deprecated; requests auto-route to gemini-3.5-flash-lite, where reasoning cannot be off.",
        _GEMINI_SOURCES,
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
    ),
    _record(
        "gemini-2.5-flash-lite",
        "off_capable",
        "Legacy 2.5 model: reasoning_effort=none disables thinking. Access limited to prior users; reasoning cannot be off on Gemini 3/4.",
        _GEMINI_SOURCES,
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
    ),
)

_ABLITERATION = (
    _record(
        "abliterated-model",
        "off_capable",
        "Chat Completions reasoning_effort none disables; Responses reasoning.effort none disables.",
        ("https://docs.abliteration.ai/capabilities/thinking", "https://docs.abliteration.ai/models"),
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    ),
    _record(
        "abliterated-model-large-flash",
        "off_capable",
        "Reasoning can be off. Underlying DeepSeek V4.1-Flash-1017; no alias inference.",
        ("https://docs.abliteration.ai/capabilities/thinking", "https://docs.abliteration.ai/models"),
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    ),
    _record(
        "abliterated-model-large",
        "off_capable",
        "Deprecated. Reasoning can be off.",
        ("https://docs.abliteration.ai/capabilities/thinking", "https://docs.abliteration.ai/models"),
        chat_pair=_pair({"reasoning_effort": "none"}, {"reasoning_effort": "high"}),
        responses_pair=_pair({"reasoning": {"effort": "none"}}, {"reasoning": {"effort": "high"}}),
    ),
    _record(
        "abliterated-model-large-v2",
        "reasoning_only",
        "none/disabled selects low effort with a hidden trace, not reasoning off. Responses high is valid; max is not.",
        ("https://docs.abliteration.ai/capabilities/thinking", "https://docs.abliteration.ai/models"),
    ),
)

_RECORDS = (*_OPENAI, *_CLAUDE, *_QWEN_OLD, *_QWEN_NEW, *_KIMI, *_DEEPSEEK, *_GLM, *_GEMINI, *_ABLITERATION)


def _build_index() -> MappingProxyType:
    index: dict[str, _Record] = {}
    for record in _RECORDS:
        for identifier in (record.canonical_id, *record.aliases):
            key = identifier.strip().casefold()
            if key in index:
                raise RuntimeError(f"Duplicate reasoning catalog ID: {identifier}")
            index[key] = record
    return MappingProxyType(index)


_INDEX = _build_index()


def lookup_support(model_id: str) -> CatalogSupport:
    key = model_id.strip().casefold()
    record = _INDEX.get(key)
    if record is None and "/" in key:
        record = _INDEX.get(key.rsplit("/", 1)[1])
    if record is None:
        return CatalogSupport(None, "unknown", None, None, "", ())
    return CatalogSupport(
        record.canonical_id,
        record.support,
        record.chat_pair,
        record.responses_pair,
        record.conditions,
        record.sources,
    )
