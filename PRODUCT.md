# Product

<!-- impeccable:product-schema 1 -->

## Platform

linux

Native Linux desktop application. Impeccable's platform vocabulary currently has no Linux desktop value; this record deliberately uses `linux` rather than implying a web, iOS, Android, or cross-platform adaptive interface. Preserve the existing native desktop application.

## Users

Total beginners and non-power users. Someone else supplies their API address and key; the interface should not assume familiarity with model testing, detector terminology, or interpreting statistical results.

Their primary job is to investigate which model an endpoint might serve using fingerprint detection. Comparing response speed is a secondary job, not the main entry path for future UX work.

## Product Purpose

LLM Model Tester helps users run fingerprint detection against selected endpoint models and understand the returned evidence and its limits. It also compares models' streaming responsiveness using repeatable requests and checks advertised reasoning-off/on controls as a separate workflow.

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
- Reasoning checks send requests only to models explicitly advertised as supporting off, through endpoint metadata or a user-entered source note. A model name is not capability evidence; conflicting or invalid claims cannot be overridden.
- Make exact off/on controls visible with guided presets and validated Advanced JSON. Low/minimal is on; excluding or hiding reasoning is not off. After advertised-off qualification, default to a bounded sweep of the configured pair plus exploratory validated dialects; retain a single-control option. Every variant receives three fixed prompts in both directions, six planned slots, with independent output-token and response-time limits and visible variable request estimates.
- Report request acceptance and off/on findings separately for each exact control variant. Positive reasoning evidence survives incomplete work; negative findings require three complete explicit zero-token responses with answers and no reasoning evidence within that variant. Missing usage is Inconclusive, not zero. No response proves hidden internal state; HTTP 200 acceptance does not prove the control was honored, and HTTP 400/422 rejection does not identify the responsible field.
- Rejecting a request with HTTP 400/422 skips only that variant's rejected direction's remaining probes while other work continues. Authentication failure stops the queue; completed and partial evidence remains available.
- Saved declarations and configured controls apply only to the exact profile, endpoint, protocol, and model. ID-only discovery needs a sourced declaration. Preserve session-only results and immutable original claims/settings, including the sweep mode and concrete variant payloads.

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
