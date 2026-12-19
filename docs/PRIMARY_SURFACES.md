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

- **Target:** `llm_model_tester/window.py:745` (`_build_results_page`)
- **Mode:** Operate / Read
- **Role:** Primary measurement surface for reviewing streaming responsiveness summaries, per-model details, and individual run outcomes.
- **Interconnected secondary/tertiary surfaces:**
  - Per-model queue and `Queue history` disclosure with progress and terminal states.
  - Selected-model reading panel, per-run outcome details, `What the timings mean` disclosure, `Technical details` disclosure, and unavailable-value/measurement caveats.
  - Empty state with `Set up speed comparison`.
  - Original-test context, collapsed `Original test settings`, session-only notice, and action row (`Copy results`, `Change models`, `Back to Setup`, `Replace results and run`).
  - Replacement review dialog (`Review current setup`) and close review dialog (`Close LLM Model Tester?`).
