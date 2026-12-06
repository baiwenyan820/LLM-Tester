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
have been checked; Speed and Reasoning keep optional-key behavior. The expandable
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

## Reasoning controls

Choose `Reasoning controls` to check off/on controls for every selected model.
A reviewed bundled catalog annotates exact IDs and explicit aliases as off-capable,
reasoning-only, or partial-off. Unknown IDs receive an exploratory check too;
mandatory, conflicting, or malformed endpoint metadata is advisory, not a veto.
Fetch models again after changing the endpoint or protocol. Invalid saved controls
block the affected model until corrected or reset to automatic.

Starting controls follow this precedence: valid scoped override → catalog pair
documented for the selected protocol → usable endpoint metadata → protocol-valid
generic candidate. Catalog support guides testing; neither a matching name nor
HTTP acceptance proves a gateway honors the control. Matching trims/casefolds the
ID, checks the exact full ID before its final slash basename, and uses explicit
aliases only. Requests keep the original model ID. There is no substring, family,
or arbitrary-suffix inference and no public Octalabs identity mapping.

The catalog includes source-verified historical and current IDs, not predictions
about future families. Availability is separate from capability, and providers may
remap old IDs. Source URLs, retrieval revisions, and any conditions are bundled;
there are no runtime catalog downloads or updates.

The per-model `Controls…` dialog puts its active preset, applicable positive effort,
and an always-visible `Will send` preview of the exact off/on payload first.
`Advanced JSON` exposes the editors immediately, with format guidance; JSON is
validated live, with errors beside the affected controls and exact validation
details in the tooltip. An invalid preview says `Will not send: correct the JSON
controls below.` `Save` stays disabled until the controls are valid. Advisory
catalog provenance, native source links, and endpoint metadata stay in secondary
disclosures. `Reset to automatic` is available only for a matching saved override,
including an invalid or duplicate override. It asks for confirmation before
removing the saved pair for the exact profile/endpoint/protocol/model scope and
using automatic controls next. Cancel preserves the override and unsaved editor
text; a saving failure preserves the override and dialog. Low/minimal is positive
on effort, never off; exclude/hide settings only suppress display and are not off.

By default, `Try multiple disabling parameters` runs a bounded parameter sweep.
The configured off/on pair runs first, followed by distinct exploratory controls
from the existing validated catalogue. Chat Completions tries seven dialects:
`reasoning_effort`, `reasoning.effort`, `reasoning.enabled`, `thinking.type`,
`enable_thinking`, `chat_template_kwargs.enable_thinking`, and
`chat_template_kwargs.thinking`. Responses tries only the two nested `reasoning`
dialects. Exact off/on pairs are deduplicated; a distinct configured pair can add
another variant. Exploratory controls are candidates, not additional support claims,
and may request effort values absent from metadata. No positive-effort magnitude
sweep is performed. Uncheck the option to test only the starting control.

Every variant receives three fixed reasoning-demanding prompts, once off and once
on, in model → variant → prompt → off/on order: six planned slots per variant.
Setup shows the actual planned request count for all testable selected models and
mode. This is a request-count estimate, not a duration estimate: duration depends
on endpoint response times. These are stimuli, not answer-quality scores or
requests for private thoughts.
Independent limits default to 4,096 output tokens and 120 seconds per response;
usage is always requested. There are no retries, arbitrary dialect guesses, or
extra baseline calls.

Reasoning results show one selectable row per model with separate off/on acceptance
and findings. Control names identify the actual frozen parameter and its off/on
values, retaining Configured or Exploratory origin. Counts distinguish
`exploratory controls planned` from `requests sent`; terminal progress reports
`N of M requests sent`, not successful checks. Select a model to read its finding
below the table; `Compare control variants` retains independent acceptance,
findings, and sent counts for every exact pair. When multiple variants exist,
`Scroll to compare all control variants.` and a persistent vertical scrollbar
make the remaining controls discoverable. A single-control check needs no comparison.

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

Every planned slot runs after earlier HTTP 400/422, 401/403, timeout, rate-limit,
server, or transport failures. Each failure remains attached to its request;
later controls, prompts, and models are still tested. There are no retries or
provider error-message parsing. Continuing after an authentication failure can
consume the entire planned request count; explicit Stop or cancellation stops
the queue and retains completed and partial responses. Unexpected worker errors
still terminate through the error boundary.

`Request evidence (6 planned checks)` retains acceptance/evidence counts, all six
planned slots, `Unavailable` versus `0` counters, answers, reasoning, and failures
for the selected control. Normal runs have no rejection-based skips; genuinely
unrun slots remain visible after stopping or a worker error. `Technical details`
freezes the catalog revision, matched ID/support, conditions, source links,
starting-control origin, metadata disagreement, and exact off/on payloads.
No live-provider finding proves hidden internal state or verifies differences
between positive effort magnitudes.

Control overrides are saved for the exact profile ID, normalized endpoint scope,
protocol, and model ID. Profile rename preserves scope; another endpoint,
protocol, profile, or model does not inherit the override. Reset affects only
that offering. Version-1 declarations migrate to version-2 overrides without
their source notes; invalid controls remain visible for correction or reset.
The sweep choice is restored with the last configuration; generated variants and
results are never saved. Results and their original provenance, mode, request
count, and exact variant pairs remain session-only and survive later Setup edits,
Stop, failures, and cancelled replacement without being relabelled.

## Results and next actions

Each workflow keeps its own results and immutable original test settings for
the current session. Its result page leads with an `Original test:` summary of
the originating profile and safe endpoint, plus a collapsed `Original test
settings` disclosure with the original selected models and measurement, detection,
or reasoning-control settings, including the full speed prompt. Later Setup or
profile edits do not relabel old results.
These settings contain no API key; endpoint user information, query, and
fragment are omitted. Results and their original settings disappear when the
app closes and are not restored. Profiles and the editable last configuration
save automatically, while keys use the storage described above.

Starting another test in the same workflow opens a native replacement review with
`Setting`, `Original`, and `Current` columns for changed settings, or a message
that the settings are unchanged or unavailable. Per-model control-plan changes
show before/after variant counts; changed payloads are marked even when counts
match. Boolean settings read `Enabled` or `Disabled`. Long values are summarized
as changed; complete current and original settings, long prompts, exact planned
controls, and source details remain available in labeled disclosures.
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
the available rows when fewer exist). At window heights of 640 px or less,
Reasoning prioritizes its header and visible model rows; the lower reading
scroller can shrink but remains the path to opened findings, request evidence,
and technical details. Disclosures stay open when explicitly expanded. Speed's
selected-model detail leads with the model name and shows each run's first-text
latency, total duration, and tokens/s without opening technical details; its
measurement caveat appears only with results. Tabs always keep the bare names
`Setup`, `Fingerprint`, `Speed`, and `Reasoning`; progress and queue history show
execution state instead of changing tab names.

`Copy results` and its inline feedback occupy a separate secondary row so copying
does not crowd navigation. `Copy results` (Ctrl+Shift+C) copies a workflow's frozen
session report to the clipboard once its evidence is no longer running. Reports
cover the original model scope and
non-sensitive settings, available measurements or fingerprint evidence, and
per-variant reasoning acceptance/findings with their limitations. Full prompts,
generated answers/reasoning, raw endpoint metadata, and API keys are excluded.
Setup edits do not change a report's original settings. Copying shows a brief inline
confirmation or failure message. Clipboard failure leaves the results intact;
copying never writes a file or restores results on restart.
