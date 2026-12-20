# Active Context — LLM Model Tester

Last updated: 2026-12-20

## Current state
- Speed comparison results show plain seconds, name fastest to start and fastest to finish plus every model needing attention, use one-phrase run-result cells with breakdown tooltips, place `What the timings mean` under the table note, keep per-run lines in a collapsed `All run times` expander while `Advanced details` stays visible, keep the table scrollbar visible, and use shortened session-note and latency queue-history wording; unchanged/unavailable replacement previews are single labels.
- GTK4 Setup uses a three-step Connection → Models → Start accordion with saved-connection controls in Connection, collapsed Advanced connection settings, collapsed Test settings with summaries, persistent scrollbars, status/validation feedback, setup shortcuts, empty-field guidance and stored-key sentinel, humanized library status with technical details, Forget key confirmation, compact filter controls, collapsible active step, and polished review-dialog spacing/copy.
- Verification after the final edits: Python compilation passed; focused 84 UI tests across Interpretation, ProgressAndStatus, LayoutAndAccessibility, ReplacementReview, RemainingCritiqueRegression, and ProvenanceAndAction classes plus the replacement review geometry test passed. Native GTK inspection at 1000×760 and 820×600 covered plain seconds, overview/attention lines, short run-result cells, visible narrow table scrollbar, help placement, expanded `All run times`, help, and `Advanced details`, unchanged replacement preview, queue summary, and shortened session note.
- Fingerprint chunk-stall limits and the manual **Update library** action are implemented; the background startup check remains read-only, and Update library is hidden when the installed library is current. Disposable real update passed earlier (81 to 83 models, pinned package/workspace entries, one detector entry, no staging leftovers).
- Persistence schemas, key handling, session-only results, report redaction, and fingerprint detector behavior remain unchanged.

## Recent changes
- Applied `../SPEED_RESULTS_BEGINNER_COPY_PLAN.md`: switched default speed results to plain seconds and concise overview/detail copy, added fastest-to-start and complete needs-attention overview, moved help under the table note, collapsed per-run lines into `All run times`, shortened run-result cells/session note/queue-history wording, made table overflow scrolling visible, and simplified unchanged/unavailable replacement previews; updated focused UI regressions and inspected native GTK states; no commit created.
- Applied `../SPEED_RESULTS_REWORK_PLAN.md`: reworked the Speed comparison summary/table/detail surface and queue-history wording, updated UI regressions and README/PRIMARY_SURFACES docs, and inspected native GTK visual states; no commit created.
- Applied the Setup critique fixes plan: removed misleading placeholders, added stored-key sentinel and secondary placeholder styling, humanized library status/technical details, standardized connection copy, confirmed Forget key with AlertDialog, compacted Clear filter and disabled no-op bulk actions, allowed active-step collapse, shortened default protocol summary, polished review dialog, hid Update library when current, and updated tests/visual smoke; no commit created.
- Overhauled GTK4 Setup with the three-step accordion, saved connections, plain-language copy, Test settings summaries, persistent scrollbars, status/validation feedback, shortcuts, regression tests, and README/glossary updates; no commit created.
- Made the manual fingerprint check available at idle, removed update-pending gating, and updated status/README copy; kept read-only startup checks and busy/close guards.

## Next steps
1. No follow-up remains from `../SPEED_RESULTS_BEGINNER_COPY_PLAN.md`; complete any separate updater/package-manager reconciliation if still needed.

## Open questions / blockers
- Updater package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
