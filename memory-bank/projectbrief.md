# Project Brief — LLM Model Tester

## Goal
A small desktop tool for comparing the streaming responsiveness of OpenAI-compatible chat models using the same prompt and repeatable runs.

## Requirements
- Configure named endpoint profiles and API keys.
- Fetch available models, select models, and run a sequential comparison queue.
- Report first-byte latency, time to first text, total duration, throughput when token usage is available, and stream-gap statistics.
- Show per-run output, reasoning, errors, and per-model summaries.
- Persist profiles without storing API keys in profile JSON.

## Scope boundaries
Results remain session-only. The current app is a desktop latency comparison tool, not a model-quality evaluator, hosted service, or parallel load generator.
