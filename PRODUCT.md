# Product

<!-- impeccable:product-schema 1 -->

## Platform

linux

Native Linux desktop application. Impeccable's platform vocabulary currently has no Linux desktop value; this record deliberately uses `linux` rather than implying a web, iOS, Android, or cross-platform adaptive interface. Preserve the existing native desktop application.

## Users

Total beginners and non-power users. Someone else supplies their API address and key; the interface should not assume familiarity with model testing, detector terminology, or interpreting statistical results.

Their primary job is to investigate which model an endpoint might serve using fingerprint detection. Comparing response speed is a secondary job, not the main entry path for future UX work.

## Product Purpose

LLM Model Tester helps users run fingerprint detection against selected endpoint models and understand the returned evidence and its limits. It also compares models' streaming responsiveness using repeatable requests and checks reasoning-off/on controls as a separate workflow.

Success means a beginner can choose models, start the intended test, recognize progress or failure, and understand what the result does and does not establish without needing power-user knowledge.

## Operating Context

Users receive a connection address and key, create or select an endpoint profile, load available models, select models, and start a test. They inspect progress and results and can stop an active test.

Fingerprint detection, latency comparison, and reasoning-control checks are separate workflows. Existing workflow details live in `memory-bank/productContext.md`; domain meanings and measurement definitions live in `GLOSSARY.md`. Existing technical constraints, persistence behavior, and commands live in `memory-bank/techContext.md` rather than being duplicated here.

## Capabilities and Constraints

- Keep fingerprint detection, latency comparison, and reasoning-control checks; prioritize fingerprint detection in future beginner-facing UX decisions.
- Preserve credential handling and session-only results. Restoring the last configuration must not be presented as restoring previous results.
- A fingerprint ranking is evidence relative to a fixed reference bank, not proof of the upstream model's identity. Confidence must not be described as certainty or general accuracy.
- Response-speed measurements are not answer-quality scores. Missing measurements are unavailable, not zero.
- Preserve the native desktop workflow; initialization does not authorize replacing the stack, changing detector behavior, or removing existing functionality.
- Reasoning checks allow every selected model, including reasoning-only, partial-off, unknown, and contradictory endpoint metadata. A reviewed bundled catalog provides advisory exact-ID support knowledge, not proof or availability. Invalid or unsafe request controls block only the affected model until corrected or reset.
- Make exact off/on controls visible with optional guided presets and validated Advanced JSON; no source note is required. Starting controls use a valid scoped override, then a catalog pair documented for the selected protocol, then usable endpoint metadata, then a protocol-valid generic candidate. Metadata cannot veto a catalog pair. Low/minimal is on; excluding or hiding reasoning is not off. Default to a bounded sweep and retain a single-control option. Every variant receives three fixed prompts in both directions, six planned slots, with independent output-token and response-time limits and visible request estimates.
- Report request acceptance and off/on findings separately for each exact control variant. Positive reasoning evidence survives incomplete work; negative findings require three complete explicit zero-token responses with answers and no reasoning evidence within that variant. Missing usage is Inconclusive, not zero. No response proves hidden internal state; HTTP 200 acceptance does not prove the control was honored, and HTTP 400/422 rejection does not identify the responsible field.
- Every planned reasoning probe continues after earlier request failures, including HTTP 400/422 and 401/403. No retries or provider-message parsing; explicit Stop or cancellation stops the queue. Completed and partial evidence remains available.
- Saved control overrides apply only to the exact profile, endpoint, protocol, and model. Legacy declarations migrate without their source-note claim role; invalid controls remain visible for correction or explicit reset. Results freeze catalog revision, matched ID/support, conditions, sources, starting-control origin, metadata disagreement, settings, and concrete variant payloads for the session. Catalog coverage includes source-verified historical IDs and explicit aliases, never future-family or arbitrary-suffix inference.

## Product Principles

1. Make the next useful step obvious. Guide users from model selection to a fingerprint result they can interpret.
2. Prefer plain language. Explain necessary technical terms where users encounter them, while preserving their precise meanings.
3. Make ordinary use easy. Provide helpful defaults and keep advanced settings outside the main path without removing access to them.
4. Make waiting and recovery understandable. Show progress, explain errors with a concrete next action, and preserve completed work when stopping.
5. Be honest about evidence and persistence. Distinguish a likely candidate from verified identity and settings from saved results.

## Accessibility & Inclusion

Beginner comprehension is an explicit product requirement. Essential instructions, result limitations, and recovery steps must not depend on unexplained acronyms, statistical expertise, or power-user habits. Preserve native keyboard and assistive-technology access when changing the interface.

## Open Decisions

No visual style, palette, typography, or replacement design system was selected during initialization. These product priorities guide later scoped design work; the current screens have not yet been redesigned or assessed for beginner usability.
