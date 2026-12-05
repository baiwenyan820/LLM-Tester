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

## Speed comparison

Each endpoint profile chooses Chat Completions (the default) or Responses.
Responses requests use `/responses`; Responses always reports token usage, so
the usage option is disabled for those profiles.

The speed results table has four summary columns: Model, Time to first text
(ms), Total duration (s), and Tokens/s. Select a model for attempted and
successful run counts, first-byte latency, completion token count, decode
throughput, all stream-gap statistics, content, reasoning, errors, and finish
reasons. Summary measurements are medians of successful runs; unavailable
measurements are not zero. The timing explanation describes how these
measurements are taken.

## Fingerprint detection

`Fingerprint detection` is selected by default when no saved configuration
exists (or its test type is missing or invalid). An explicitly saved mode is
restored unchanged. The secondary mode, `Speed comparison`, measures streaming
responsiveness, not answer quality.

Fingerprint detection reuses the selected endpoint profile and selected models.
`Rounds requested` controls how many detection rounds run (1–20, default 1), and
`Timeout (s)` applies to each response (5–600, default 120).

Each round sends three sequential number-generation prompts. One detector
process per model runs every configured round, and results arrive per model.
The fixed detector settings are the profile's protocol (Chat Completions or
Responses), relaxed scoring, three samples per round, no image, no tokenizer
probe, and no update check.

Start stays in a compact persistent footer so it remains available while Setup
scrolls, at the cost of some model-list height. The footer shows the next
requirement when blocked, otherwise the selected scope (`Selected: model-a,
model-b +3`); its tooltip and Start's accessible description include every
selected name. The Models actions row reports how many models are shown by
the filter, not how many are selected. Filtering does not clear hidden selections;
`Select all shown` and `Clear shown` affect only the visible models. Empty and
no-match guidance appears inside the model list. After a successful fetch,
focus moves to the first model and a one-time hint explains Space to toggle it.
Both workflows require a valid base URL and at least one selected model.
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
and a separate `Probability within library` column. A complete ranking is labelled `Round 1 complete`
for one requested round, or `Round 1 complete · 1/2 scored` when only one of two
requested rounds scored. Complete describes that scored round, not completion
of every requested round. Other evidence statuses are Partial ranking,
Uncalibrated ranking, No identified reply, and No ranking; they are not
probabilities. Failed and Stopped describe execution outcomes, so retained
scored evidence can remain available after a later failure or stop.

The selected-model details explain the candidate, evidence status, and any
eligible “Probability within the fingerprint library.” Sample and round
failures, incomplete-evidence warnings, and recovery guidance remain visible.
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
the current session. Its result page shows the originating profile and safe
endpoint summary, plus a collapsed `Original test settings` disclosure with the
original selected models and measurement or detection settings, including the
full speed prompt. Later Setup or profile edits do not relabel old results.
These settings contain no API key; endpoint user information, query, and
fragment are omitted. Results and their original settings disappear when the
app closes and are not exported or restored. Profiles and the editable last
configuration save automatically, while keys use the storage described above.

Starting another test in the same workflow asks you to confirm replacing its
existing results. Cancel keeps those results and original settings; Replace
clears only that workflow's results after the new test passes validation. The
other workflow's results and original settings remain intact.

Completed result pages offer `Run again`, `Change models`, and `Back to Setup`.
`Run again` uses the current Setup settings, not the original test settings,
through the same validation and replacement confirmation. `Change models`
returns to that workflow's model picker and fetches models if none are
available; `Back to Setup` returns to that workflow without starting a test.
These actions are unavailable while a test or confirmation decision is active.
