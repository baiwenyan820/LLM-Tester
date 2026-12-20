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
alongside textual progress (`2 of 5 models` or `3 of 10 runs`). When the queue
stops, its disclosure collapses to a summary; fingerprint detection keeps
`Finished`, `Finished with errors`, `Stopped`, and `Not run` counts, while Speed
comparison uses compact plain counts such as
`1 finished · 1 with errors · 1 stopped (1 with errors) · 1 not run`. Opening
`Queue history` keeps each model's terminal detail, including models not run
after an interruption. Speed comparison's terminal states use plain wording
such as `The run succeeded.`, `All 2 runs failed.`,
`1 of 2 runs succeeded; 1 failed.`, `Stopped after 1 of 3 runs.`, and
`Error before a result was recorded.` Completed results and evidence remain
available. These are execution outcomes, independent of evidence status and
probability.

The model row shows the latest scored round's top candidate, an `Evidence` column,
and separate `Ranked rounds` and `Probability within library` columns. A complete
ranking is labelled `Round 1 complete`, even when fewer requested rounds scored.
Complete describes that scored round, not completion of every requested round.
Other evidence statuses are Partial ranking, Uncalibrated ranking,
No identified reply, and No ranking; they are not
probabilities. Failed and Stopped describe execution outcomes, so retained
scored evidence can remain available after a later failure or stop.

The selected finding leads with the model and top library candidate, or explains
that there is no usable identity evidence or candidate ranking. `Probability within
the fingerprint library` is available only for calibrated complete rankings.
The reading separates `Found:` (the latest ranked round and its evidence status),
`Limits:` (library-relative evidence, not verified endpoint identity), and `Next:`
(one next action) in three separate visible blocks. Fewer scored rounds than
requested remain explicit. Stopped or failed work keeps completed evidence;
reported HTTP errors give status-specific recovery, while unknown causes point
to the errors for diagnosis. With no ranking, check the endpoint, Protocol, and
usable replies before retrying. More rounds offer another attempt at usable
evidence, not identity confirmation or a combined, stronger result. Partial rankings
point to sample errors, uncalibrated rankings remain leads without probability,
and replies unlike normal model output point back to the endpoint and Protocol.
`How to interpret fingerprint rankings` keeps the calibration explanation available.
Sample and round failures remain visible. The collapsed `Technical details`
disclosure contains raw detector terminology, scores, and every round's returned
candidate ranking. Failures, including HTTP 401 and 403, are recorded for the
current model and the next selected model continues. Speed comparison also keeps
every scheduled repetition after a failed request. A finished queue means all
attempts finished, not that all succeeded. If a key is invalid for every model,
each scheduled request will fail; use Stop to end the queue early.

A ranking is relative to the fingerprint library and is not proof of the
upstream model's identity. Confidence is the calibrated closed-set probability
of the top candidate within that library, shown only when three valid samples
produced a calibrated ranking; it is not general accuracy or identity certainty.

## Results and next actions

Each workflow keeps its own results and immutable original test settings for
the current session. Its result page leads with the selected finding or speed
summary and table, then gives an `Original test:` summary; Speed comparison
shows the originating profile name (or endpoint when unnamed) and appends
` · Responses` only when the Responses protocol was used, while fingerprint
detection keeps its profile, safe endpoint, and protocol summary. A collapsed
`Original test settings` disclosure holds the original selected models and
measurement or detection settings, including the full speed prompt.
Later Setup or profile edits do not relabel old results.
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
`Copy results` (fingerprint detection), its inline feedback, `Change models`,
`Back to Setup`, and `Replace results and run` in one action row below the
evidence and original-test context. Back to Setup and Change models have no
special primary or destructive styling. `Replace results and run` is
destructive-styled for Speed comparison and has no special styling for
fingerprint detection; replacement still requires its review.
`Back to Setup` (Alt+Left) returns without starting a test.
`Replace results and run` (Ctrl+R) uses current Setup, not the recorded original
settings, through the same validation and replacement review.
`Change models` (Ctrl+M) returns to that workflow's model picker, fetching models
if none are available. Repeat actions and Setup edits are unavailable while a test,
replacement decision, or close review is active.

Both result pages put the selected finding or speed summary before the model
table, with further detail and expandable evidence in the lower reading scroller.
Provenance, the session-only notice, and actions follow the result panes; Speed
comparison places separators before its queue history and provenance when
results exist. The two-pane layout preserves the table's measured header and first
two rows (or the available rows when fewer exist), the shared horizontal
scrolling, and the lower pane's measured minimum height. Disclosures stay open
when explicitly expanded. Speed's selected-model detail leads with the model
name, gives a plain interpretation and per-run outcomes (grouping repeated
failures by reason), and keeps raw measurements, per-run status/HTTP, errors,
and generated response and reasoning text inside the collapsed `Advanced details`
disclosure; `What the timings mean` explains the columns in plain language, and
the measurement caveat appears only with results. When no run succeeds, Speed
uses reported HTTP status to give one plain recovery action naming `Replace
results and run`: check key/access for 401 or 403, wait for rate limiting (429),
retry later for a server error, check Base URL and Protocol for 404, or review
Protocol and test settings for 400. Without a recognized status, it points to
the connection address and network and the errors in `Advanced details`;
applicable Responses protocol-switch guidance names the same action. Tabs keep
the names `Setup`, `Fingerprint results`, and `Speed comparison results`;
progress and queue history show execution state instead of changing tab names.

`Copy speed report` / `Copy results` (Ctrl+Shift+C) copies a workflow's frozen
session report to the clipboard once its evidence is no longer running. Reports
cover the original model scope and non-sensitive settings, available
measurements or fingerprint evidence, and their limitations. Full prompts,
generated answers/reasoning, extra service details, and API keys are excluded.
Setup edits do not change a report's original settings. Copying shows a brief inline
confirmation or failure message. Clipboard failure leaves the results intact;
copying never writes a file or restores results on restart.

Result actions remind you that results last only in this window and to copy a report
before closing. Closing with results or a running test opens a review, rather than
immediately discarding evidence. `Keep open` is the default; Escape or closing the
review also keeps the app open. `Close and discard` accepts the loss and stops any
running test. When idle, the review offers `Copy fingerprint report` and/or
`Copy speed report` for workflows with results, using the same privacy exclusions
and showing copy feedback. Copying is unavailable while a test runs: keep the
window open, stop the test, then copy. With neither results nor active work, closing
needs no review. If saving profiles or settings fails, the window stays open and
the evidence remains available.
