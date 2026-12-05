# Active Context — LLM Model Tester

Last updated: 2026-12-05

## Current state
- `../OPENAI_RESPONSES_PROTOCOL_PLAN.md` is implemented: per-profile Chat Completions/Responses protocol persistence, Responses streaming measurement in `api.py`, runner and detector passthrough, setup selector with usage disabled for Responses, and protocol-labelled provenance snapshots.
- Focused verification passes: compile check, 135 tests across `tests.test_api tests.test_runner tests.test_profiles tests.test_fingerprint`, and 86 GTK UI tests including both new protocol cases.
- `../LLM_TESTER_CRITIQUE_FIXES_PLAN.md` is implemented: setup order and footer, fingerprint-first results, evidence/probability separation, technical-details disclosure, four-column speed table, immutable provenance snapshots, completed-result actions, duplicate-profile disambiguation, accessible rows, and selected-row contrast repair.
- `../LLM_MODEL_TESTER_IMPECCABLE_PLAN.md` is implemented: compact setup with fetch-reveal/focus and model-selection gating, consolidated connection/key status, effective Responses usage and retry guidance, round-labelled evidence with requested-round scope, determinate detection progress, collapsible speed technical details, row-count pane fit, and Ctrl+R/Ctrl+M result shortcuts.
- `../LLM_MODEL_TESTER_CRITIQUE_FIXES_PLAN.md` is implemented: compact footer scope, `N shown` counts, in-list placeholders, fetch-focus reveal that survives layout, per-model waiting queues and textual progress, scoped evidence labels, `Rounds requested`, and natural-height detail panes that preserve speed run detail when Technical details expands.
- Full verification passes: `py_compile`, 251 tests via `python3 -m unittest discover -s tests`, and 88 native GTK 4 captures at 1000×760 and 820×600 in Breeze light and Adwaita dark. Visual smoke used isolated config and mocked persistence; real config was not touched.
- `../LLM_CRITIQUE_FIXES_PLAN.md` is implemented: Models-section reveal alignment, one shared speed reading scroller, collapsed `Queue history` with execution outcomes, two-line probability scope, bound progress captions, hidden empty failure area, and window-scoped Breeze scrollbar minimums. Verification: 254 tests pass; four isolated GTK snapshots (820×600, 1000×760; Breeze, Adwaita dark) plus a four-combination terminal probe confirmed collapsed rows are unmapped, expansion reveals terminal rows, and speed error text stays in the shared reader. No provider or detector traffic.
- Live provider smoke against the configured Octalabs endpoint completed exactly one speed request and one fingerprint round: speed returned HTTP 200 with 36 tokens; fingerprint returned `Complete ranking` (1/1 round, 97%, no sample errors). Both used the real worker/session APIs, not `MainWindow`; live UI event rendering remains unverified.
- Local profile config was overwritten by a throwaway smoke harness. The user chose to quarantine those fake files as `.smoke-overwrite-20261205T003542`. A new active NBGATE profile/config is now present; it was left untouched. The original pre-smoke contents were not recovered.

## Recent changes
- Implemented `LLM_CRITIQUE_FIXES_PLAN.md` with UI regressions, README/GLOSSARY updates, and four isolated theme/size snapshots.
- Implemented the critique fixes plan with GTK regressions, README/GLOSSARY updates, and an 88-capture native visual matrix.
- Implemented the Impeccable critique plan with GTK UI regressions and native snapshot smoke verification.
- Added OpenAI Responses protocol support end to end and updated README/GLOSSARY terminology.
- Implemented the approved critique fixes across fingerprint evidence, speed summaries, result provenance/actions, setup discovery, accessibility, and selection contrast.

## Next steps
1. Confirm the active NBGATE profile/config is the intended local setup; the prior contents remain unrecovered.
2. Isolate `XDG_CONFIG_HOME` before imports and keep persistence patches active in future UI smoke drivers.
3. Live-test a Responses-only endpoint through the UI; protocol verification currently uses mock and loopback responses.
4. When another explicit live allowance is granted, exercise discovery/start/event handling through `MainWindow` against the provider.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Live UI integration remains unverified; only worker/session live calls were performed.
