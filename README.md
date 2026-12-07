# LLM Model Tester

A small GTK4 desktop tool for comparing the streaming latencies of models
exposed by OpenAI-compatible Chat Completions or Responses endpoints, with a
separate fingerprint detection workflow that ranks model outputs against a
fixed fingerprint library. Profiles (name, base URL, and protocol) are saved to
`$XDG_CONFIG_HOME/llm-model-tester/profiles.json`; API keys are stored in the
desktop Secret Service. Test results, including detection reports, exist only
for the current session.

## Requirements

- Python 3.10+ with PyGObject and GTK 4
- `python-httpx` (Arch Linux: `sudo pacman -S python-httpx`)
- A Secret Service provider for persistent keys (otherwise keys last only for
  the session)
- Node.js 22+ and pnpm for fingerprint detection

## Install

From this directory, install the pinned detector dependency:

```bash
pnpm install
```

The detector is `lmfpd` 0.0.1796327400986, installed under `node_modules/` and
not committed. The app uses this local executable at runtime; it never installs
or updates the detector.

## Run

```bash
python3 -m llm_model_tester
```

## Test

```bash
python3 -m unittest discover -s tests -v
```

Fingerprint detection tests alone:

```bash
python3 -m unittest tests.test_fingerprint -v
```

Focused networking, queue, and saved-settings checks (run these from this directory;
isolate configuration before importing the application):

```bash
isolation=$(mktemp -d)
XDG_CONFIG_HOME="$isolation" PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -B -m unittest tests.test_api tests.test_runner tests.test_profiles -v
XDG_CONFIG_HOME="$isolation" PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -B -m unittest tests.test_ui -v
```

## Speed comparison

Each endpoint profile chooses Chat Completions (the default) or Responses.
Responses requests use `/responses`; Responses always reports token usage, so
the usage option is disabled for those profiles.

The speed results table has five summary columns: Model, Runs, Time to first
text (ms), Total duration (s), and Tokens/s. Runs shows successful/planned runs
as `1/5 ok · 1 failed · 3 not run` when evidence is incomplete.
Planned runs come from the original test's `Runs per model`, not later Setup
edits. Attempted runs were started; successful runs completed successfully;
failed attempts and unrun work remain separate. Select a model for successful,
planned, attempted, failed, and unrun counts, first-byte latency, completion token
count, decode throughput, all stream-gap statistics, content, reasoning, errors,
and finish reasons. Individual run outcomes read `Succeeded`, `Failed`, or
`Cancelled`. Summary measurements are medians of successful runs; unavailable
measurements are not zero. The timing explanation describes how these
measurements are taken.

## Fingerprint detection

`Fingerprint detection` is selected by default when no saved configuration
exists (or its test type is missing or unsupported). A saved supported mode is
restored unchanged; obsolete tasks fall back to fingerprints. The secondary mode,
`Speed comparison`, measures streaming responsiveness, not answer quality.

Fingerprint detection reuses the selected endpoint profile and selected models.
`Rounds requested` controls how many detection rounds run (1–20, default 1), and
`Timeout (s)` applies to each response (5–600, default 120).

Each round sends three sequential number-generation prompts. One detector
process per model runs every configured round, and results arrive per model.
The fixed detector settings are the profile's protocol (Chat Completions or
Responses), relaxed scoring, three samples per round, no image, no tokenizer
probe, and no update check.

Start stays in a compact persistent footer beside a wrapping requirement or scope
hint so it remains available while Setup scrolls. When ready, the hint shows the
selected scope (`Selected: model-a, model-b +3`); its tooltip and Start's accessible
description include every selected name. The Models actions row reports how many
models are shown by the filter, not how many are selected. Filtering does not clear hidden selections;
`Select all shown` and `Clear shown` affect only the visible models. Empty and
no-match guidance appears inside the model list. After a successful fetch,
focus moves to the first model and a one-time hint explains Space to toggle it.
Ready restored connections start collapsed; new or invalid addresses and connection
errors open the fields. Fingerprint's missing-key recovery opens after saved keys
have been checked; Speed keeps optional-key behavior. The expandable
`Connection` summary shows the safe endpoint, protocol, and key readiness while
collapsed; opening it leaves detailed key status beside the key field. Endpoint
user information, query, and fragment are omitted. `Models` appears before
`Test settings`; its non-expanding list grows from 96 to 200 px and scrolls when
needed, keeping Setup usable at 820×600. `Cancel fetch` stops waiting and discards
late discovery events without changing existing models or selections.
An already-sent request may still finish in its worker or reach the existing timeout;
this does not cancel a remote request. Test `Stop` remains separate: it appears
only while the test queue is active, and stays visible but disabled while stopping.
All workflows require a valid base URL and at least one selected model.
Fingerprint detection also
requires a nonempty API key and the installed local detector. `Speed comparison`
requires a prompt and keeps its optional-key behavior for endpoints that accept
requests without a key. The app never installs or updates the detector.

While either test runs, a per-model queue shows waiting and running states
alongside textual progress (`2 of 5 models` or `3 of 10 runs`). When the queue
stops, its disclosure collapses to a summary with `Finished`, `Finished with
errors`, `Stopped`, and `Not run` counts; opening `Queue history` keeps each
model's terminal detail, including models not run after an interruption.
Completed results and evidence remain available. These are execution outcomes,
independent of evidence status and probability.

The model row shows the latest scored round's top candidate, an Evidence status,
and separate `Rounds scored` and `Probability within library` columns. A complete
ranking is labelled `Round 1 complete`, even when fewer requested rounds scored.
Complete describes that scored round, not completion of every requested round.
Other evidence statuses are Partial ranking, Uncalibrated ranking,
No identified reply, and No ranking; they are not
probabilities. Failed and Stopped describe execution outcomes, so retained
scored evidence can remain available after a later failure or stop.

The selected finding leads with the model and top library candidate, or explains
that there is no usable identity evidence or candidate ranking. `Probability within
the fingerprint library` is available only for calibrated complete rankings.
`How to interpret fingerprint rankings` keeps the calibration explanation available.
Sample and round failures, incomplete-evidence warnings, and recovery remain visible.
The collapsed `Technical details` disclosure contains raw detector terminology,
scores, and every round's returned candidate ranking. Ordinary failures are
recorded and the next model continues. An HTTP 401 or 403 stops the run after
the current model's process exits.

A ranking is relative to the fingerprint library and is not proof of the
upstream model's identity. Confidence is the calibrated closed-set probability
of the top candidate within that library, shown only when three valid samples
produced a calibrated ranking; it is not general accuracy or identity certainty.

## Results and next actions

Each workflow keeps its own results and immutable original test settings for
the current session. Its result page leads with an `Original test:` summary of
the originating profile and safe endpoint, plus a collapsed `Original test
settings` disclosure with the original selected models and measurement or detection
settings, including the full speed prompt. Later Setup or
profile edits do not relabel old results.
These settings contain no API key; endpoint user information, query, and
fragment are omitted. Results and their original settings disappear when the
app closes and are not restored. Profiles and the editable last configuration
save automatically, while keys use the storage described above.

Starting another test in the same workflow opens a native replacement review with
`Setting`, `Original`, and `Current` columns for changed settings, or a message
that the settings are unchanged or unavailable. Boolean settings read `Enabled`
or `Disabled`. Long values are summarized as changed; complete current and original
settings and long prompts remain available in labeled disclosures.
Review these before choosing `Replace and run`. Cancel is the default. The dialog
warns that replaced results cannot be recovered. Cancel, Escape, or closing the
review keeps results and original settings; acceptance clears only that workflow
after the new test passes validation. Other workflows remain intact.

Completed result pages offer `Replace results and run`, `Change models`, and
`Back to Setup`. `Back to Setup` (Alt+Left) is the safe primary navigation and
returns without starting a test. The destructive `Replace results and run`
(Ctrl+R) uses current Setup, not the recorded original settings, through the same
validation and replacement review. `Change models` (Ctrl+M) is secondary and
returns to that workflow's model picker, fetching models if none are available.
Repeat actions and Setup edits are unavailable while a test or replacement
decision is active.

All result pages keep context and navigation above the model table, with selected
findings and expandable evidence in one lower reading scroller. The normal
two-pane layout preserves the table's measured header and first two rows (or
the available rows when fewer exist). Disclosures stay open when explicitly expanded. Speed's
selected-model detail leads with the model name and shows each run's first-text
latency, total duration, and tokens/s without opening technical details; its
measurement caveat appears only with results. Tabs always keep the bare names
`Setup`, `Fingerprint`, and `Speed`; progress and queue history show
execution state instead of changing tab names.

`Copy results` and its inline feedback occupy a separate secondary row so copying
does not crowd navigation. `Copy results` (Ctrl+Shift+C) copies a workflow's frozen
session report to the clipboard once its evidence is no longer running. Reports
cover the original model scope and
non-sensitive settings, available measurements or fingerprint evidence, and their
limitations. Full prompts, generated answers/reasoning, raw endpoint metadata,
and API keys are excluded.
Setup edits do not change a report's original settings. Copying shows a brief inline
confirmation or failure message. Clipboard failure leaves the results intact;
copying never writes a file or restores results on restart.
