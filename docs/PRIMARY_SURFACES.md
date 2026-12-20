# Primary Critique Surfaces

## Setup

- **Target:** `llm_model_tester/window.py:341` (`_build_setup_page`)
- **Mode:** Operate
- **Role:** Main entry surface for choosing the task (Fingerprint detection or Speed comparison), configuring the endpoint profile and connection, fetching and selecting models, tuning workflow settings, and starting or stopping a test.
- **Interconnected secondary/tertiary surfaces:**
  - Connection form with `Advanced connection settings` disclosure, profile actions, safe endpoint summary, key status, and `Forget key` feedback.
  - Models section with filter, selection actions, shown/selected/hidden counts, empty/no-match guidance, and `Review selected models` disclosure.
  - Task-specific settings stacks: Speed comparison prompt/runs/`Advanced`, and Fingerprint detection rounds/timeouts plus fingerprint-library status, explicit update action, progress, and recovery guidance.
  - Persistent footer with Start, requirement/scope hint, and scroll-overflow hint.
  - Secondary dialogs/confirmations, including `Delete profile` confirmation.

## Fingerprint detection results

- **Target:** `llm_model_tester/window.py:1105` (`_build_fingerprints_page`)
- **Mode:** Operate / Read
- **Role:** Primary evidence surface for reviewing fingerprint detection progress, ranked model results, and the selected model's finding and limits.
- **Interconnected secondary/tertiary surfaces:**
  - Progress row with taller progress bar and count beside it, status line, and `Model queue` / `Queue history` disclosure slot directly below status with compact lowercase counts and plain terminal outcomes.
  - Content-sized, page-scrolling results surface (no fixed split pane): answer-first card (`Likely ...` / `Possible match: ...` / `No usable model match` / plain failure answer, one caveat, and a headed `What went wrong` block with plain causes when failures exist), comparison table with `Model`, `Rounds`, `Latest match`, `Result`, and `Match in library` headers and whole-row sizing, collapsed `Technical details` containing raw errors/HTTP statuses/ranking dump, then shared provenance (`Original test:` plus ` · Responses` only for Responses), collapsed `Original test settings`, session-only notice, and action row (`Copy fingerprint report`, `Change models`, `Back to Setup`, destructive-styled `Replace results and run`).
  - Collapsed `How this result is calculated` disclosure inside the answer card containing three short help bullets, state-specific probability-unavailable reason when relevant, and detailed `Found`, cross-round consistency, `Limits`, and `Next` lines.
  - Empty state with `Set up fingerprint detection`; waiting state explaining that results appear as each model finishes.
  - Replacement review dialog (`Review current setup`) and close review dialog (`Close LLM Model Tester?`) with horizontal secondary copy buttons (`Copy speed report`, `Copy fingerprint report`).

## Speed comparison results

- **Target:** `llm_model_tester/window.py:950` (`_build_results_page`)
- **Mode:** Operate / Read
- **Role:** Primary measurement surface for reviewing the fastest-finisher summary, per-model comparison table, and selected-model plain outcomes.
- **Interconnected secondary/tertiary surfaces:**
  - Summary overview (`Fastest finisher`), comparison table with a subtle leader highlight in Total time, and caption explaining units, directions, and unavailable `—` values.
  - Selected-model divider and plain detail header, interpretation, per-run outcome list in a framed vertical scroller, collapsed `Advanced details` (raw measurements, per-run status/HTTP, errors, generated response and reasoning text), and collapsed `What the timings mean` help.
  - Per-model queue and `Queue history` disclosure below the table/detail with compact speed terminal outcomes and counts (`1 finished · 1 with errors · 1 stopped (1 with errors) · 1 not run`).
  - Empty state with `Set up speed comparison`.
  - Original-test summary (`Original test:` plus ` · Responses` only for the Responses protocol), collapsed `Original test settings`, session-only notice, and action row (`Copy speed report`, `Change models`, `Back to Setup`, destructive-styled `Replace results and run`).
  - Replacement review dialog (`Review current setup`) and close review dialog (`Close LLM Model Tester?`) with horizontal secondary copy buttons (`Copy speed report`, `Copy fingerprint report`).
