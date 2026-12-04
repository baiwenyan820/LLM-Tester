# Active Context — LLM Model Tester

Last updated: 2026-12-04

## Current state
- The application implements profile management, model discovery, configurable streaming comparisons, summaries, and per-run details; see `systemPatterns.md`.
- Automated coverage exists for streaming/API edge cases, queue behavior, profile persistence, and key-store behavior. Desktop UI and live-provider behavior have not been verified during this setup.
- A private GitHub repository has been created under the authenticated account. Tracker and engineering-skill conventions are defined in `docs/agents/`.

## Recent changes
- Replaced placeholder memory-bank content with source-grounded project documentation.
- Configured GitHub Issues, the default triage vocabulary, and single-context domain-doc consumption.

## Next steps
1. Smoke-test profile editing, model selection, cancellation, and result details in a graphical desktop.
2. Validate a comparison against the intended provider and confirm persistent-key behavior with its desktop Secret Service.
