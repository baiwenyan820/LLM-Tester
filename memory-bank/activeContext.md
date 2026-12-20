# Active Context — LLM Model Tester

Last updated: 2026-12-20

## Current state
- Speed comparison results keep the detail pane behind a collapsed `Details for <model>` expander (hidden when no rows), fit whole table rows, use plain seconds and pieces/s, show fastest starter/finisher and attention lines, use `worked / failed / stopped / not run` vocabulary in table, queue history, reports, and status, replace the help expander with the `What the timings mean` popover, and size replacement/close dialogs to content; destructive buttons use the theme error color.
- GTK4 Setup uses a three-step Connection → Models → Start accordion with saved-connection controls in Connection, collapsed Advanced connection settings, collapsed Test settings with summaries, persistent scrollbars, status/validation feedback, setup shortcuts, empty-field guidance and stored-key sentinel, humanized library status with technical details, Forget key confirmation, compact filter controls, collapsible active step, and polished review-dialog spacing/copy.
- Verification after the final edits: Python compilation passed; 28 targeted tests across Interpretation, ProgressAndStatus, LayoutAndAccessibility, ReplacementReview, Replacement, CloseReview, LoopbackUi, SetupOverhaulRegression, RemainingCritiqueRegression, and modified regressions passed; native KWin `CaptureActiveWindow` inspection at 1000×760 and 820×600 with a disposable X11 harness confirmed whole rows/no scrollbar at default, expanded detail with all 5 run lines, help popover with unchanged table geometry, compact replacement dialog, and error-color destructive buttons; copy sweep showed only allowed fingerprint/setup hits.
- Fingerprint chunk-stall limits and the manual **Update library** action are implemented; the background startup check remains read-only, and Update library is hidden when the installed library is current. Disposable real update passed earlier (81 to 83 models, pinned package/workspace entries, one detector entry, no staging leftovers).
- Persistence schemas, key handling, session-only results, report redaction, and fingerprint detector behavior remain unchanged.

## Recent changes
- Applied `../SPEED_RESULTS_CRITIQUE_FIXES_PLAN.md`: hid Speed results detail behind an outer expander, refit latency panes with whole-row fitting and forced allocation after position fits, replaced help with a popover, clarified speed units/recovery/vocabulary and fastest-starter highlighting, sized replacement/close dialogs to content, styled destructive buttons with error color, updated focused UI regressions, and inspected native X11 visual states; no commit created.
- Applied `../SPEED_RESULTS_BEGINNER_COPY_PLAN.md`: switched default speed results to plain seconds and concise overview/detail copy, added fastest-to-start and complete needs-attention overview, moved help under the table note, collapsed per-run lines into `All run times`, shortened run-result cells/session note/queue-history wording, made table overflow scrolling visible, and simplified unchanged/unavailable replacement previews; updated focused UI regressions and inspected native GTK states; no commit created.
- Applied `../SPEED_RESULTS_REWORK_PLAN.md`: reworked the Speed comparison summary/table/detail surface and queue-history wording, updated UI regressions and README/PRIMARY_SURFACES docs, and inspected native GTK visual states; no commit created.
- Applied the Setup critique fixes plan: removed misleading placeholders, added stored-key sentinel and secondary placeholder styling, humanized library status/technical details, standardized connection copy, confirmed Forget key with AlertDialog, compacted Clear filter and disabled no-op bulk actions, allowed active-step collapse, shortened default protocol summary, polished review dialog, hid Update library when current, and updated tests/visual smoke; no commit created.
- Overhauled GTK4 Setup with the three-step accordion, saved connections, plain-language copy, Test settings summaries, persistent scrollbars, status/validation feedback, shortcuts, regression tests, and README/glossary updates; no commit created.

## Next steps
1. No follow-up remains from `../SPEED_RESULTS_CRITIQUE_FIXES_PLAN.md`; complete any separate updater/package-manager reconciliation if still needed.

## Open questions / blockers
- Updater package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
