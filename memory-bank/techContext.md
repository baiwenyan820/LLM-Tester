# Tech Context

## Stack
- Python 3.10+; PyGObject with GTK 4.
- `httpx` for synchronous HTTP streaming on worker threads.
- Optional Secret Service bindings (`gi.repository.Secret`) and a desktop provider for persistent keys.
- Standard-library `unittest` and a loopback mock HTTP server.
- Node.js 22+ and pnpm for fingerprint detection.
- Detector dependency pinned in `package.json` and `pnpm-lock.yaml`: `lmfpd` 0.0.1796327400986. It installs under `node_modules/`, which is not committed.
- Python code has no dependency manifest, pinned dependency versions, lockfile, or configured lint/type-check script.

## Commands
Run from the project root:
- Install detector dependencies: `pnpm install` (offline: `pnpm install --offline`)
- Launch: `python3 -m llm_model_tester`
- All tests: `python3 -m unittest discover -s tests -v`
- Focused fingerprint tests: `python3 -m unittest tests.test_fingerprint tests.test_fingerprint_update -v`
- Fingerprint guard syntax and settings tests: `node --check llm_model_tester/fpd_stall_guard.cjs` and `python3 -B -m unittest tests.test_fingerprint tests.test_profiles -v`
- GTK restore tests (requires a display): `python3 -m unittest tests.test_ui -v`
- Other focused tests (isolated `XDG_CONFIG_HOME` before imports; loopback `NO_PROXY`): `python3 -B -m unittest tests.test_api tests.test_runner tests.test_profiles -v`
- Compile check: `python3 -m py_compile llm_model_tester/*.py`
- Arch HTTP dependency (requires approval for privileged installation): `sudo pacman -S python-httpx`

## Persistence
Profiles: `$XDG_CONFIG_HOME/llm-model-tester/profiles.json`, defaulting to `~/.config/llm-model-tester/profiles.json`; schema version 1. Last configuration: `$XDG_CONFIG_HOME/llm-model-tester/config.json`, schema version 2, mode 600. Versions 1 and 2 load ordinary settings; unsupported tasks fall back to fingerprints. Obsolete keys are ignored on load without rewriting the file and dropped on the next normal save. Unsupported versions use defaults. API keys are stored separately; measurement and detection results are not persisted.

## Constraints
Do not commit API keys, user profile data, or `node_modules`. Fingerprint detection requires a nonempty API key; latency comparison keeps an optional key. Initial detector installation is manual; explicit in-app updates never invoke a package manager. After updating, run plain `pnpm install` to reconcile the lockfile. GUI validation needs a display; persistent keys need Secret Service. Endpoint redirects remain disabled. Updater redirects are manually restricted to HTTPS registry.npmjs.org; proxy settings are respected. Successful release checks alone are cached for six hours. Never treat SSE chunks as exact tokens or estimate throughput without server token usage. Rankings remain library-relative, not proof of identity.
