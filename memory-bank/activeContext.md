# Active Context — LLM Model Tester

Last updated: 2026-12-19

## Current state
- Speed comparison results lead with a fastest-finisher overview and five-column plain comparison table, keep raw measurements/generated text in collapsed `Advanced details`, show plain per-run outcomes and `What the timings mean` help, and use compact queue-history wording; fingerprint detection keeps its existing evidence/disclosure behavior.
- GTK4 Setup uses a three-step Connection → Models → Start accordion with saved-connection controls in Connection, collapsed Advanced connection settings, collapsed Test settings with summaries, persistent scrollbars, status/validation feedback, setup shortcuts, empty-field guidance and stored-key sentinel, humanized library status with technical details, Forget key confirmation, compact filter controls, collapsible active step, and polished review-dialog spacing/copy.
- Verification after the final edits: Python compilation passed; full `tests.test_ui` passed 211 tests, including the speed rework regressions. Native GTK widget snapshots at 1000×760 and 820×600 covered completed success/failure/unavailable rows, failed selected model, expanded Advanced details and help, and narrow table two-row fit.
- Fingerprint chunk-stall limits and the manual **Update library** action are implemented; the background startup check remains read-only, and Update library is hidden when the installed library is current. Disposable real update passed earlier (81 to 83 models, pinned package/workspace entries, one detector entry, no staging leftovers).
- Persistence schemas, key handling, session-only results, report redaction, and fingerprint detector behavior remain unchanged by the Setup overhaul.

## Recent changes
- Applied `../SPEED_RESULTS_REWORK_PLAN.md`: reworked the Speed comparison summary/table/detail surface and queue-history wording, updated UI regressions and README/PRIMARY_SURFACES docs, and inspected native GTK visual states; no commit created.
- Applied the Setup critique fixes plan: removed misleading placeholders, added stored-key sentinel and secondary placeholder styling, humanized library status/technical details, standardized connection copy, confirmed Forget key with AlertDialog, compacted Clear filter and disabled no-op bulk actions, allowed active-step collapse, shortened default protocol summary, polished review dialog, hid Update library when current, and updated tests/visual smoke; no commit created.
- Overhauled GTK4 Setup with the three-step accordion, saved connections, plain-language copy, Test settings summaries, persistent scrollbars, status/validation feedback, shortcuts, regression tests, and README/glossary updates; no commit created.
- Made the manual fingerprint check available at idle, removed update-pending gating, and updated status/README copy; kept read-only startup checks and busy/close guards.
- Added configurable fingerprint chunk inactivity limits, restored settings, report provenance, and actionable stall recovery while preserving response-start and speed-comparison limits.

## Next steps
1. No follow-up remains from `../SPEED_RESULTS_REWORK_PLAN.md`; complete any separate updater/package-manager reconciliation if still needed.

## Open questions / blockers
- Updater package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
