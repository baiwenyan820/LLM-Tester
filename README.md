# LLM Model Tester

A small GTK4 desktop tool for comparing the streaming latencies of
OpenAI-compatible chat models, with a separate fingerprint detection workflow
that ranks model outputs against a fixed detector reference bank. Profiles (name
and base URL) are saved to `$XDG_CONFIG_HOME/llm-model-tester/profiles.json`;
API keys are stored in the desktop Secret Service. Test results, including
detection reports, exist only for the current session.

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

## Fingerprint detection

`Fingerprint detection` is selected by default when no saved configuration
exists (or its test type is missing or invalid). An explicitly saved mode is
restored unchanged. The secondary mode, `Speed comparison`, measures streaming
responsiveness, not answer quality.

Fingerprint detection reuses the selected endpoint profile and selected models.
`Rounds` controls how many detection rounds run (1–20, default 1), and
`Timeout (s)` applies to each response (5–600, default 120).

Each round sends three sequential number-generation prompts. One detector
process per model runs every configured round, and results arrive per model.
The fixed detector settings are Chat Completions, relaxed scoring, three
samples per round, no image, no tokenizer probe, and no update check.

Start remains disabled until the selected workflow's prerequisites are present;
the hint beside it explains the next requirement. Both workflows require a
valid base URL and at least one selected model. Fingerprint detection also
requires a nonempty API key and the installed local detector. `Speed comparison`
requires a prompt and keeps its optional-key behavior for endpoints that accept
requests without a key. The app never installs or updates the detector.

The model row shows the latest scored round's top candidate and a confidence
status. The detail view shows every round's returned candidate ranking,
validity, evidence, and errors. Ordinary failures are recorded and the next
model continues. An HTTP 401 or 403 stops the run after the current model's
process exits.

Results are session-only and disappear when the app closes; profiles and settings
save automatically, while keys use the storage described above. Starting another
test in the same workflow asks you to confirm replacing its existing results.
Cancel keeps those results; Replace clears only that workflow's results after
the new test passes validation. The other workflow's results remain intact.

A ranking is relative to the detector's reference bank and is not proof of the
upstream model's identity. Confidence is a closed-set probability within that
bank and requires three valid samples and a calibrated ranking.
