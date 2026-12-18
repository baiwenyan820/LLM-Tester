# Project Brief — LLM Model Tester

## Goal
A small desktop tool for comparing the streaming responsiveness of OpenAI-compatible chat models using the same prompt and repeatable runs, and for running a separate fingerprint detection workflow against the installed detector reference bank.

## Requirements
- Configure named endpoint profiles and API keys.
- Fetch available models, select models, and run a sequential comparison queue.
- Report first-byte latency, time to first text, total duration, throughput when token usage is available, and stream-gap statistics.
- Show per-run output, reasoning, errors, and per-model summaries.
- Persist profiles without storing API keys in profile JSON.
- Run fingerprint detection for selected models with configurable rounds, response-start timeout, and between-chunk stall limit, showing per-model progress, latest candidate and confidence, and each round's ranking and errors.
- Stop fingerprint detection while retaining completed model results.
- Show installed library details, check release availability in the background, and explicitly update an existing detector with verification and rollback while preserving session results.

## Scope boundaries
Results remain session-only. The latency comparison's runner, measurements, and result model are unchanged by fingerprint detection. Fingerprint detection is not a Comparison; its ranking is relative to the detector's reference bank and is not proof of the upstream model's identity. The app is a desktop comparison and detection tool, not a model-quality evaluator, hosted service, parallel load generator, or initial detector installer.
