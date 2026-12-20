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

- **Target:** `llm_model_tester/window.py:859` (`_build_fingerprints_page`)
- **Mode:** Operate / Read
- **Role:** Primary evidence surface for reviewing fingerprint detection progress, ranked model results, and the selected model's finding and limits.
- **Interconnected secondary/tertiary surfaces:**
  - Per-model queue and `Queue history` disclosure with progress and terminal states.
  - Selected finding blocks (`Found`, `Limits`, `Next`), probability explanation, calibration disclosure, failure details, and `Technical details` ranking dump.
  - Empty state with `Set up fingerprint detection`.
  - Original-test context, collapsed `Original test settings`, session-only notice, and action row (`Copy results`, `Change models`, `Back to Setup`, `Replace results and run`).
  - Replacement review dialog (`Review current setup`) and close review dialog (`Close LLM Model Tester?`).

## Speed comparison results

- **Target:** `llm_model_tester/window.py:886` (`_build_results_page`)
- **Mode:** Operate / Read
- **Role:** Primary measurement surface for reviewing the fastest-finisher summary, per-model comparison table, and selected-model plain outcomes.
- **Interconnected secondary/tertiary surfaces:**
  - Summary overview (`Fastest finisher`), comparison table with a subtle leader highlight in Total time, and caption explaining units, directions, and unavailable `—` values.
  - Selected-model divider and plain detail header, interpretation, per-run outcome list in a framed vertical scroller, collapsed `Advanced details` (raw measurements, per-run status/HTTP, errors, generated response and reasoning text), and collapsed `What the timings mean` help.
  - Per-model queue and `Queue history` disclosure below the table/detail with compact speed terminal outcomes and counts (`1 finished · 1 with errors · 1 stopped (1 with errors) · 1 not run`).
  - Empty state with `Set up speed comparison`.
  - Original-test summary (`Original test:` plus ` · Responses` only for the Responses protocol), collapsed `Original test settings`, session-only notice, and action row (`Copy speed report`, `Change models`, `Back to Setup`, destructive-styled `Replace results and run`).
  - Replacement review dialog (`Review current setup`) and close review dialog (`Close LLM Model Tester?`).
