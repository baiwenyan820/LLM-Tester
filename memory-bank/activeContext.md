# Active Context — LLM Model Tester

Last updated: 2026-12-04

## Current state
- The application implements profile management, model discovery, configurable streaming comparisons, and a separate fingerprint detection workflow; see `systemPatterns.md`.
- Confirmed beginner-facing product priorities are recorded in `PRODUCT.md`; initialization changed documentation only, not the interface.
- The last profile and test settings (test type, rounds, timeouts, runs, max tokens, usage check, prompt, and selected models) are restored at startup from the config file described in `techContext.md`; changes save automatically and on window close. API keys remain in the secret store.
- Fingerprint detection streams the detector's progress lines into the status line with a live elapsed ticker and pulsing bar.
- Automated coverage includes streaming/API edge cases, queue behavior, profile and last-config persistence, key-store behavior, fingerprint command/environment/report/session handling, detector progress streaming, and GTK restore smoke tests. The focused fingerprint and UI suites and the full suite pass (122 tests), `python3 -m py_compile llm_model_tester/*.py` passes, a real-config restart smoke restored the profile, fields, and checked models with `config.json` mode `600`, and the detector failure path passes against the loopback mock server with valid JSON, zero scored rounds, and no key leakage.
- A live Coarena detection against `ergo-1-0` completed twice and ranked `ergo-1.0` first, but both rounds produced only one valid of three samples (length truncation and one HTTP 503), so the status was `Partial` rather than a calibrated confidence. The Node fetch default IPv6 connection to Coarena was reset; the live run used `NODE_OPTIONS=--dns-result-order=ipv4first`. Live latency-provider behavior remains unverified.
- A private GitHub repository has been created under the authenticated account. Tracker and engineering-skill conventions are defined in `docs/agents/`.

## Recent changes
- Initialized Impeccable product context; see `PRODUCT.md` for the confirmed audience, task priority, and UX principles.
- Restored the last configuration at startup, saved it on field changes and close, and streamed detector progress into the fingerprint status line.
- Verified the detector against live Coarena `ergo-1-0`; two sessions produced a partial 1-of-3 ranking with `ergo-1.0` first and no credential leakage.
- Added the separate fingerprint detection workflow: pinned local detector dependency, standard-library worker/session and report parsing, Fingerprints page, tests, documentation, and memory-bank updates.
- Established initial domain vocabulary in `GLOSSARY.md`; glossary-map and ADR creation remain deferred.

## Next steps
1. Determine whether the Coarena length truncation is expected for Ergo 1.0 at its configured effort, and whether three valid samples can be obtained without changing detector settings.
2. Decide whether to document `NODE_OPTIONS=--dns-result-order=ipv4first` as a host workaround or make detector networking resilient to Node IPv6 connection resets.
3. Smoke-test profile editing, model selection, cancellation, and result/detail rendering in a graphical desktop.
4. Validate a latency comparison against the intended provider and confirm persistent-key behavior with its desktop Secret Service.
