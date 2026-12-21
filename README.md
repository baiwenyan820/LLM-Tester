# LLM Model Tester

A small GTK4 desktop tool for comparing the streaming latencies of models
exposed by OpenAI-compatible Chat Completions or Responses endpoints, with a
separate fingerprint detection workflow that ranks model outputs against a
fingerprint library. Profiles (name, API address, and protocol) are saved to
`$XDG_CONFIG_HOME/llm-model-tester/profiles.json`; API keys are stored in the
desktop Secret Service. Test results, including detection reports, exist only
for the current session.

## Upstream attribution

Fingerprint detection is powered by `lmfpd`, the CLI version of
[Dubias by Ikaleio](https://lm.ikale.io/). Credit for the fingerprint detector
and its reference library belongs to the upstream
[Ikaleio/dubias project](https://github.com/Ikaleio/dubias).

LLM Model Tester provides the GTK desktop interface, endpoint profiles, test
queue, and result presentation around that CLI. Its separate speed-comparison
workflow measures streaming responsiveness; it is not part of the upstream
fingerprint detector.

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

The initial detector is `lmfpd` 0.0.1796327400986, installed under `node_modules/`
and not committed. The app uses this local executable and can update an existing
installation; initial installation still requires the command above.

### Update the fingerprint library

Fingerprint setup shows the installed version, library build date, and model count.
The app checks for a newer release in the background; successful checks are cached
for six hours and a failed check does not mean the library is current. Choose
**Update library** to perform a fresh check and install a newer release
immediately. The complete detector package is downloaded and installed, not just
its reference data; progress reports downloading, verification, and installation.
The updated library applies on the next detection, and the old package entry is
removed after the new link and pins are verified.

Updates wait until tests and replacement/close reviews are inactive. While an
update runs, Start, Fetch, replacement, and report actions are unavailable. Closing
after acceptance waits for cancellation or transaction completion rather than
interrupting a package swap. Profiles, credentials, and existing session results
are preserved; old results remain evidence relative to the library used originally.

After a successful update, run plain `pnpm install` in this directory to reconcile
the lockfile and package store. The app never runs a package manager itself. Close
other app instances and do not run a package manager during an update. Restart other
instances after reconciliation before using the new library.

Downloads are restricted to the registry over HTTPS and checked against every
supplied checksum before extraction. This trusts the registry and publisher; checksums
do not protect against a compromised publisher. Archive paths, types, and resource
usage are bounded. A command-line startup check does not prove detection accuracy,
binary compatibility, or compatibility with every endpoint.

The old package is removed only after the new link and pins have been verified.
Ordinary commit failures attempt rollback, but the link and two pin files are not
one crash-atomic transaction. Do not interrupt power during installation. If cleanup
or rollback fails, follow the reported paths and recovery message; do not assume the
old version is still active. Existing stale package/staging paths are refused rather
than deleted automatically. Changed dependency graphs require the reported
`pnpm add --save-exact lmfpd@<new-version>` command instead of in-app installation.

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
python3 -m unittest tests.test_fingerprint tests.test_fingerprint_update -v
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

The speed results surface leads with a plain-language summary and a five-column
comparison table: Model, Run results, Starts answering, Total time, and Answer
speed. The summary names the fastest finisher (lowest median total time among
models with successful runs, with ties resolved by selected-model order) and
appends a short failed-model clause. Run results uses plain outcomes such as
`Worked`, `All 5 worked`, `All 5 failed`, and
`1 of 5 worked · 1 failed · 3 not run` when evidence is incomplete. The leader's
Total time cell is subtly bolded; missing values show `—` with an explanatory
tooltip and are never zero. Caption text explains that lower times and higher
answer speed are faster, measurements include network delays, and `—` means
unavailable. Planned runs come from the original test's `Runs per model`, not
later Setup edits. Attempted runs were started; successful, failed, stopped,
and unrun work remain separate. Summary measurements are the median of
successful runs.

Selecting a model shows plain details below the table: a plain interpretation
with typical start, total time, and answer speed (or their unavailability),
plain per-run outcomes that group repeated failures by reason, and latency
recovery guidance naming `Replace results and run`. The collapsed
`Advanced details` disclosure keeps raw measurements (first byte, time to first
text, total, tokens/s, stream-gap statistics, token counts, finish reasons,
decode throughput), per-run status and HTTP codes, errors, and generated
response and reasoning text. The collapsed `What the timings mean` disclosure
explains each table column in plain language. The overview, table note, and
collapsed disclosures are visible by default; detailed measurements and
generated text stay behind `Advanced details`.

## Fingerprint detection

`Fingerprint detection` is selected by default when no saved configuration
exists (or its test type is missing or unsupported). A saved supported mode is
restored unchanged; obsolete tasks fall back to fingerprints. The secondary mode,
`Speed comparison`, measures streaming responsiveness, not answer quality.

Fingerprint detection reuses the selected endpoint profile and selected models.
`Rounds` controls how many detection rounds run (1–20, default 1).
`Response wait limit (s)` applies to each response (5–600, default 120) and waits
for response start; in streaming mode, that means the first byte. `Stop if no
data arrives (s)` (5–600, default 60) stops a streamed response if no new data
arrives for that long, between chunks after the first chunk.

Each round sends three sequential number-generation prompts. One detector
process per model runs every configured round, and results arrive per model.
The fixed detector settings are the profile's protocol (Chat Completions or
Responses), relaxed scoring, three samples per round, no image, no tokenizer
probe, and no update check.

Setup uses three accordion steps: `1. Connection`, `2. Models`, and `3. Start`.
One step is open at a time, and the collapsed steps show summaries. Setup opens
Connection when it needs attention, otherwise Models when no models are selected,
otherwise Start. Connection keeps the saved-connection selector, New and Delete,
the API address and API key fields, and a collapsed Advanced connection section
for Name, Protocol, and protocol help. Ready restored connections stay collapsed
until attention is needed; new or invalid addresses and connection errors open
Connection. Fingerprint's missing-key recovery opens it after saved keys have been
checked; Speed keeps optional-key behavior. A new unnamed connection is shown as
`Unnamed connection` and takes its name from the API address host when saved; Delete
connection is hidden while the single connection is empty. The collapsed Connection summary shows
the safe endpoint, protocol, and key readiness, adding the profile name only when
there is more than one profile; opening it leaves detailed key status beside the
key field. Endpoint user information, query, and fragment are omitted.

Models shows the chosen scope and `Fetch models`; while fetching, a spinner and
`Cancel fetch` remain visible. `Cancel fetch` stops waiting and discards late
discovery events without changing existing models or selections. An already-sent
request may still finish in its worker or reach the existing timeout; this does
not cancel a remote request. A failed fetch stays in Models with a plain error and a
collapsed `Details` disclosure showing the raw error; an empty result also stays in
Models with retry guidance and focuses `Fetch models` again. The model list grows from 96 to 280 px and scrolls
when needed, keeping Setup usable at 820×600. `Filter models` narrows the visible
rows; `Clear filter` appears when the filter has text and no visible rows.
Filtering does not clear hidden selections; `Select all visible` and `Clear visible`
affect only the visible models. The Models summary shows the shown, selected, and
filter-hidden selected counts, for example `1 shown · 6 selected · 5 selected hidden by filter`.
When all selected models are filtered out, it reads `N selected hidden by filter`.
`Review selected models (N)` opens the full selected-model list. Empty and no-match
guidance appears inside the model list. After a successful fetch, focus moves to
the first model and a one-time hint explains Space to toggle it.

Start shows the test summary and `Start`; while Start is collapsed, its step summary
describes the mode, the rounds or runs, and the response wait limit or prompt kind.
Expanding Start shows the test settings directly. Speed's
prompt defaults to a short example and the settings are `Prompt`, `Runs per model`,
`Max reply length (tokens)`, `Stop if no data arrives (s)`, `Maximum time per run
(s)`, and `Ask for reported token counts`. Fingerprint settings are `Rounds`,
`Response wait limit (s)`, `Stop if no data arrives (s)`, `Samples per round`,
`Parallel responses`, and `Update check`, with `What these settings mean` available
below them. Start stays in a compact persistent footer beside a wrapping
requirement or scope hint so it remains available while Setup scrolls. When ready,
the hint shows the selected scope (`Selected: model-a, model-b +3`); its tooltip
and Start's accessible description include every selected name. Setup scrollbars
remain visible so long content stays discoverable. Test `Stop` remains separate:
it appears only while the test queue is active, and stays visible but disabled
while stopping. Setup shortcuts are Ctrl+Enter for Start, Ctrl+Shift+F for Fetch
models, and Ctrl+F for the model filter.
All workflows require a valid API address and at least one selected model.
Fingerprint detection also requires a nonempty API key and the installed local
detector. `Speed comparison` requires a prompt and keeps its optional-key behavior
for endpoints that accept requests without a key. Initial detector installation
remains manual; library updates are explicit and separate from detection.

While either test runs, a per-model queue shows waiting and running states
alongside textual progress (`2 of 5 models` or `3 of 10 runs`). Fingerprint
detection places its `Model queue` / `Queue history` disclosure directly below
the status line, next to a taller progress bar with its count beside it (for
example, `1 of 2 models finished`). Running status reads plainly, such as
`Testing beta-model — round 1 of 2 · 14s`, and terminal status distinguishes
stopped, failed, and finished work. Completed status also names errors, for
example `Finished: 5 models · 1 finished with errors.` When the queue stops, its disclosure
collapses to a summary using compact plain counts such as
`Queue history — 1 finished · 1 finished with errors · 1 stopped (1 with errors) · 1 not run`.
Opening `Queue history` keeps each model's terminal detail, including models not
run after an interruption; fingerprint rows use plain outcomes such as
`Finished · 2 of 2 rounds ranked.`, `Stopped · 1 of 2 rounds ranked.`, and
`Finished with errors · 1 of 2 rounds ranked · the service is limiting requests.`,
while missing results read `Not run`, `Stopped · no result returned.`, or
`Finished with errors · no result returned.`. Speed comparison uses the same
compact count style and plain outcomes such as `The run succeeded.`,
`All 2 runs failed.`, `1 of 2 runs succeeded; 1 failed.`,
`Stopped after 1 of 3 runs.`, and `Error before a result was recorded.`
Completed results and evidence remain available. These are execution outcomes,
independent of evidence status and probability.

The fingerprint table columns are `Model`, `Rounds`, `Latest match`, `Result`,
and `Match in library`. `Rounds` shows how many rounds produced a ranking out
of the requested rounds. `Latest match` shows the first candidate in the latest
ranked round; each round is ranked separately and the table shows the latest
round with a ranking, not a combined result. `Result` uses plain outcome labels:
`Complete`, `Partial`, `Uncalibrated`, `Not usable yet`, and `No ranking`.
Complete describes that scored round, not completion of every requested round.
For `Not usable yet`, the match cell shows `—` rather than leaking a candidate.
`Match in library` shows the calibrated closed-set percentage only when
available; otherwise it shows `—`. Failed and Stopped are execution outcomes, so
retained scored evidence can remain available after a later failure or stop.

The selected-model card starts with `Model: <name>`, then leads with a plain
answer and one caveat. A calibrated complete ranking reads, for example,
`Likely Alpha-First — 75% within the installed library` with the caveat that
this is within the installed library only and does not verify the endpoint's
identity. Partial or uncalibrated rankings read `Possible match: ...` without a
percentage; the uncalibrated caveat says the library could not calculate one
from this round's scores. No usable match reads `No usable model match`. A
failure with no ranked round reads `No result this time` with a caveat naming
the action, such as `Nothing was ranked for this model. Wait, then choose
Replace results and run.`; a stopped model with no ranked round reads
`Detection was stopped before a model could be identified` with a caveat
telling the user to choose Replace results and run to try again. Failed cards
never claim completed evidence is kept when nothing was ranked. A `What went
wrong` block appears only when there are failures and lists each plain cause
once without raw HTTP codes or error prose; a stop with no failure leaves it
hidden. The collapsed `How this result is calculated` disclosure contains
three help bullets defining the percentage, the need for all three usable
replies in a calibratable round, and the table labels `Partial` and
`Uncalibrated`, plus the state-specific reason no percentage is shown when
applicable, and the detailed `Found`, cross-round consistency, `Limits`, and
`Next` lines. When no round ranked, the caveat carries the next step and the
duplicate `Next` line stays hidden. Only calibrated complete rankings show a
percentage; other states are not probabilities. Fewer scored rounds than
requested remain explicit. Stopped or failed work keeps completed evidence
only when a round actually ranked.
Raw detector terminology, scores, HTTP statuses, errors, and every round's
returned candidate ranking stay in the collapsed `Technical details`
disclosure. Failures, including HTTP 401 and 403, are recorded for the current
model and the next selected model continues. Speed comparison also keeps every
scheduled repetition after a failed request. A finished queue means all
attempts finished, not that all succeeded. If a key is invalid for every model,
each scheduled request will fail; use Stop to end the queue early.

A ranking is relative to the fingerprint library and is not proof of the
upstream model's identity. Confidence is the calibrated closed-set probability
of the top candidate within that library, shown only when three valid samples
produced a calibrated ranking; it is not general accuracy or identity certainty.

## Results and next actions

Each workflow keeps its own results and immutable original test settings for
the current session. Its result page leads with the selected finding or speed
summary and table, then gives a shared `Original test:` summary: the profile name
(or endpoint when unnamed), appending ` · Responses` only when the Responses
protocol was used. A collapsed `Original test settings` disclosure holds the
original selected models and measurement or detection settings, including the
full speed prompt; fingerprint settings keep the connection, endpoint, and
protocol there. Later Setup or profile edits do not relabel old results.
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

Completed result pages group `Copy speed report` (Speed comparison) or
`Copy fingerprint report` (fingerprint detection), its inline feedback,
`Change models`, `Back to Setup`, and `Replace results and run` in one action
row below the evidence and original-test context. Back to Setup and Change
models have no special primary or destructive styling. `Replace results and run`
is destructive-styled in both workflows; replacement still requires its review.
`Back to Setup` (Alt+Left) returns without starting a test.
`Replace results and run` (Ctrl+R) uses current Setup, not the recorded original
settings, through the same validation and replacement review.
`Change models` (Ctrl+M) returns to that workflow's model picker, fetching models
if none are available. Repeat actions and Setup edits are unavailable while a test,
replacement decision, or close review is active.

Fingerprint results use a content-sized, page-scrolling layout rather than a
fixed split pane: the answer card, comparison table, collapsed `Technical
details`, provenance, session-only notice, and actions follow one another in
the page scroller. Expanding help or technical details grows the page and
scrolls instead of squeezing the table, and the table keeps whole rows reachable
at supported window sizes. Speed comparison retains its two-pane layout with
measured header and first rows, shared horizontal scrolling, and a lower reading
scroller. Speed's selected-model detail leads with the model name, gives a
plain interpretation and per-run outcomes (grouping repeated failures by
reason), and keeps raw measurements, per-run status/HTTP, errors, and generated
response and reasoning text inside the collapsed `Advanced details` disclosure;
`What the timings mean` explains the columns in plain language, and the
measurement caveat appears only with results. When no run succeeds, Speed uses
reported HTTP status to give one plain recovery action naming `Replace results
and run`: check key/access for 401 or 403, wait for rate limiting (429), retry
later for a server error, check Base URL and Protocol for 404, or review
Protocol and test settings for 400. Without a recognized status, it points to
the connection address and network and the errors in `Advanced details`;
applicable Responses protocol-switch guidance names the same action. Tabs keep
the names `Setup`, `Fingerprint results`, and `Speed comparison results`;
progress and queue history show execution state instead of changing tab names.

`Copy speed report` / `Copy fingerprint report` (Ctrl+Shift+C) copies a
workflow's frozen session report to the clipboard once its evidence is no
longer running. Reports cover the original model scope and non-sensitive
settings, available measurements or fingerprint evidence, and their limitations.
Full prompts, generated answers/reasoning, extra service details, and API keys
are excluded. Fingerprint report fields retain canonical evidence vocabulary
such as `Rounds scored: 1/2`, `Evidence: Complete ranking`, and
`Probability within library`, independent of the plain UI labels.
Setup edits do not change a report's original settings. Copying shows a brief inline
confirmation or failure message. Clipboard failure leaves the results intact;
copying never writes a file or restores results on restart.

Result actions remind you that results last only in this window and to copy a report
before closing. Closing with results or a running test opens a review, rather than
immediately discarding evidence. `Keep open` is the default; Escape or closing the
review also keeps the app open. `Close and discard` accepts the loss and stops any
running test. When idle, the review offers `Copy fingerprint report` and/or
`Copy speed report` as normal secondary buttons in a horizontal row for workflows
with results, using the same privacy exclusions and showing copy feedback. Copying
is unavailable while a test runs: keep the window open, stop the test, then copy.
With neither results nor active work, closing needs no review. If saving profiles
or settings fails, the window stays open and the evidence remains available.
