# Active Context — LLM Model Tester

Last updated: 2026-12-06

## Current state
- The five UX priorities are shipped: result tables keep a measured header plus two rows with expandable evidence in one reading scroller; reasoning rows and comparison variants name exact frozen controls with separate off/on acceptance and findings; `Controls…` leads with preset, effort, and exact controls while catalog sources are native secondary links; Setup is compact with a scrollable model list and cancellable fetch; replacement review leads with changed fields; `Copy results` produces a frozen, redacted session report.
- Result tabs use short names with textual states (`Speed · populated`, `Fingerprint · running`, `Reasoning · empty`); tab padding is compact so 820 px windows fit all pages in tested themes.
- Focused verification passes: `py_compile`, 183 native UI tests under `DISPLAY=:1`, and isolated GTK captures at 1000×760, 900×700, and 820×600 in Breeze, Breeze-Dark, and Adwaita dark. Captures used `WidgetPaintable`/`Gdk.Texture.save_to_png`, actual clipboard readback, row focus, real compositor keyboard Down/Up selection with pointer-matching evidence, and reading-scroll checks. No live provider was contacted and secret storage was untouched.
- Earlier catalog execution work remains: every selected model with valid controls is testable; catalog support, endpoint metadata, and source links are advisory; duplicate saved controls block only that model; reasoning probes continue after request failures until completion or Stop.
- Real providers and desktop secret storage remain unverified.

## Recent changes
- Shipped the UX priorities above with measured pane sizing, compact tabs, scrollable tables, exact variant labels, controls-first reasoning dialog, cancellable fetch, changes-first replacement review, and frozen result reports; updated README and GLOSSARY.
- Completed advisory catalog support, scoped control overrides, catalog provenance in results, version-2 migration, no-skip reasoning queue, and all-model testing.
- Implemented the reasoning parameter sweep with per-variant acceptance/evidence rows, persisted mode, frozen variant plan, loopback/native regressions, and aligned README/PRODUCT/GLOSSARY.
- Added the reasoning-control check with scoped controls, independent limits, evidence telemetry, loopback tests, and a stale-exit generation guard.

## Next steps
1. Re-run the focused UI suite and compact captures after any further UI change.
2. Optionally verify a real provider when explicitly requested; evidence remains advisory.
3. Confirm the active local profile/config is intended; its prior contents remain unrecovered.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Gateway-specific routing can make a catalogued control behave differently; runtime evidence remains authoritative.
