# Active Context — LLM Model Tester

Last updated: 2026-12-04

## Current state
- The application implements profile management, model discovery, configurable streaming comparisons, and a separate fingerprint detection workflow; see `systemPatterns.md`.
- The beginner workflow follows `PRODUCT.md`: fingerprint detection is the fresh/default mode, while an explicitly saved speed comparison is restored unchanged. Both modes and their session-only results remain intact.
- The last profile and test settings (test type, rounds, timeouts, runs, max tokens, usage check, prompt, and selected models) are restored at startup from the config file described in `techContext.md`; changes save automatically and on window close. API keys remain in the secret store.
- Setup keeps Start and its next-missing-requirement hint visible outside the configuration scroller. Workflow descriptions, mode-specific key requirements, filtered-selection scope, and automatic-save/session-lifetime notices are explicit.
- Speed and fingerprint progress/status live on their respective result pages. Actionable empty states return to the intended setup mode; interpretations explain responsiveness versus answer quality and candidate evidence versus verified identity, retaining partial evidence and errors after interruption.
- Replacing existing results requires a Cancel / Replace decision for that workflow only. Failed preflight, cancellation, and dismissal preserve existing results; configuration is locked during a running test or pending decision.
- Integrated verification passed: 96 profile/UI tests, 92 detector/runner/API tests and 188 tests in the full suite, plus compilation. Isolated native renders at 1000×760 and 820×600 verified visible Start, keyboard traversal and long-name tooltips; loopback speed/auth and replacement paths are covered. GTK emitted slider-size warnings during rendering. Screen-reader and second-theme validation remain unavailable; the native detector scan returned `[]`, not a quality signal.
- A live Coarena detection against `ergo-1-0` completed twice and ranked `ergo-1.0` first, but both rounds produced only one valid of three samples (length truncation and one HTTP 503), so the status was `Partial` rather than a calibrated confidence. The Node fetch default IPv6 connection to Coarena was reset; the live run used `NODE_OPTIONS=--dns-result-order=ipv4first`. Live latency-provider behavior remains unverified.
- A private GitHub repository has been created under the authenticated account. Tracker and engineering-skill conventions are defined in `docs/agents/`.

## Recent changes
- Implemented the beginner workflow contract: fingerprint-first defaults, a persistent gated Start with adjacent prerequisites, visible result-page progress, workflow-specific replacement confirmation, actionable empty states, plain-language result interpretation, accessible native controls, and shared horizontal table scrolling for reduced windows. Both workflows, existing measurement/detector boundaries, and session-only results are preserved.
- Initialized Impeccable product context; see `PRODUCT.md` for the confirmed audience, task priority, and UX principles.
- Restored the last configuration at startup, saved it on field changes and close, and streamed detector progress into the fingerprint status line.
- Verified the detector against live Coarena `ergo-1-0`; two sessions produced a partial 1-of-3 ranking with `ergo-1.0` first and no credential leakage.
- Added the separate fingerprint detection workflow: pinned local detector dependency, standard-library worker/session and report parsing, Fingerprints page, tests, documentation, and memory-bank updates.

## Next steps
1. Determine whether the Coarena length truncation is expected for Ergo 1.0 at its configured effort, and whether three valid samples can be obtained without changing detector settings.
2. Decide whether to document `NODE_OPTIONS=--dns-result-order=ipv4first` as a host workaround or make detector networking resilient to Node IPv6 connection resets.
3. Validate full screen-reader operation and a second theme when those environments are available.
4. Validate a speed comparison against the intended endpoint and confirm persistent-key behavior with its desktop Secret Service.
