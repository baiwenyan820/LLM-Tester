# LLM Model Tester

A small GTK4 desktop tool for comparing the streaming latencies of models
exposed by OpenAI-compatible Chat Completions or Responses endpoints, with a
separate fingerprint detection workflow that ranks model outputs against a
fixed fingerprint library. Profiles (name, base URL, and protocol) are saved to
`$XDG_CONFIG_HOME/llm-model-tester/profiles.json`; API keys are stored in the
desktop Secret Service. Test results, including detection reports and reasoning-control
checks, exist only for the current session.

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

Focused networking, queue, saved-settings, and reasoning-control checks (run
these from this directory; isolate configuration before importing the application):

```bash
isolation=$(mktemp -d)
XDG_CONFIG_HOME="$isolation" PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -B -m unittest tests.test_api tests.test_runner tests.test_profiles tests.test_reasoning -v
XDG_CONFIG_HOME="$isolation" PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python3 -B -m unittest tests.test_ui -v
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

## Reasoning controls

Choose `Reasoning controls` to check whether an endpoint honors its advertised
off/on controls. Only selected models with an explicit advertised off capability
receive requests. The app recognizes supported-off endpoint metadata, not model
names or family catalogs. Unknown, on-only, invalid, and conflicting models are
skipped with visible reasons; fresh mandatory-reasoning claims cannot be overridden.
Fetch models again after changing the endpoint or protocol.

For ID-only discovery, open `Capability…` beside a model and enter an
`Advertisement source (documentation URL or note)` declaring that this offering
supports off. This is your sourced assertion, not verified documentation; the app
does not fetch the note's URL. Guided presets show exact off/on JSON before Start;
`Advanced JSON` accepts only validated reasoning controls. Low/minimal is positive
on effort, never off; exclude/hide settings only suppress display and are not off.
Settings can be saved without a source for metadata-qualified models, but do not
grant eligibility if that metadata disappears.

By default, `Try multiple disabling parameters` runs a bounded parameter sweep.
The configured off/on pair runs first, followed by distinct exploratory controls
from the existing validated catalogue. Chat Completions tries seven dialects:
`reasoning_effort`, `reasoning.effort`, `reasoning.enabled`, `thinking.type`,
`enable_thinking`, `chat_template_kwargs.enable_thinking`, and
`chat_template_kwargs.thinking`. Responses tries only the two nested `reasoning`
dialects. Exact off/on pairs are deduplicated; a distinct configured pair can add
another variant. Exploratory controls are not additional advertised claims and
may request effort values absent from metadata. No positive-effort magnitude sweep
is performed. Uncheck the option to test only the configured control.

Every variant receives three fixed reasoning-demanding prompts, once off and once
on, in model → variant → prompt → off/on order: six planned slots per variant.
Setup shows the actual planned request count for the eligible selection and mode.
These are stimuli, not answer-quality scores or requests for private thoughts.
Independent limits default to 4,096 output tokens and 120 seconds per response;
usage is always requested. There are no retries, arbitrary dialect guesses, or
extra baseline calls.

Each result row shows the model, configured/exploratory origin, exact disabling
JSON, off-request acceptance, independent off/on findings, and sent count:

- Positive reported reasoning tokens, separately reported reasoning, or structured
  reasoning evidence yields `Reasoning observed despite off` / `Reasoning observed`.
  Evidence remains meaningful even if that response later stops or truncates.
- `Off observed` requires all three off responses to complete successfully with
  answers, explicit zero reasoning tokens, and no reasoning evidence.
- `Enabled reasoning not observed` requires the same three explicit zeros for on.
  Possible ignored enable control; all three completed on requests reported zero
  reasoning tokens. Adaptive reasoning or provider telemetry may also explain this.
- Missing telemetry, incomplete streams, refusals, length/filter limits, missing
  answers, failures, or unrun work are `Inconclusive`, not proof of zero reasoning.

Request acceptance is separate from reasoning evidence: `Accepted` means HTTP
200, even if the stream later fails or is malformed, not proof the control was
honored. `Rejected` means HTTP 400/422; another request field may be responsible.
Both signals in one direction yield `Mixed`; other HTTP statuses, transport
failures, and unrun work provide no acceptance evidence (`Unknown`). Details retain
accepted/rejected/unknown/skipped/not-run counts, so Accepted does not mean every
planned request completed.

An HTTP 400/422 yields `Request rejected` and skips the remaining requests only in
that variant's rejected direction; the opposite direction, later variants, and
other models continue. HTTP 401/403 stops the whole queue. Stop and errors retain
completed and partial responses. Selected-variant details show both exact controls,
acceptance summaries, all six planned slots, `Unavailable` versus `0` counters,
and signals. Advertised claims/source provenance remain under `Technical details`.
No live-provider finding proves hidden internal state or verifies differences
between positive effort magnitudes.

Declarations and canonical controls are saved with the last configuration for the
exact profile ID, normalized endpoint scope, protocol, and model ID. Profile rename
preserves scope; another endpoint/protocol/profile/model does not inherit claims.
Removing a declaration affects only that offering. The sweep choice is restored
with the last configuration; generated variants and results are never saved.
Results and frozen provenance stay session-only. Their original mode, request
count, and exact per-model variant pairs survive later Setup/capability edits,
Stop, failures, and cancelled replacement; later edits cannot relabel a check.

## Results and next actions

Each workflow keeps its own results and immutable original test settings for
the current session. Its result page shows the originating profile and safe
endpoint summary, plus a collapsed `Original test settings` disclosure with the
original selected models and measurement, detection, or reasoning-control settings,
including the full speed prompt. Later Setup or profile edits do not relabel old results.
These settings contain no API key; endpoint user information, query, and
fragment are omitted. Results and their original settings disappear when the
app closes and are not exported or restored. Profiles and the editable last
configuration save automatically, while keys use the storage described above.

Starting another test in the same workflow asks you to confirm replacing its
existing results. Cancel keeps those results and original settings; Replace
clears only that workflow's results after the new test passes validation. The
other workflows' results and original settings remain intact.

Completed result pages offer `Run again`, `Change models`, and `Back to Setup`.
`Run again` uses the current Setup settings, not the original test settings,
through the same validation and replacement confirmation. `Change models`
returns to that workflow's model picker and fetches models if none are
available; `Back to Setup` returns to that workflow without starting a test.
These actions are unavailable while a test or confirmation decision is active.
