# Tech Context

## Stack
- Python 3.10+; PyGObject with GTK 4.
- `httpx` for synchronous HTTP streaming on worker threads.
- Optional Secret Service bindings (`gi.repository.Secret`) and a desktop provider for persistent keys.
- Standard-library `unittest` and a loopback mock HTTP server.
- No dependency manifest, pinned dependency versions, lockfile, or configured lint/type-check script is present.

## Commands
Run from the project root:
- Launch: `python3 -m llm_model_tester`
- All tests: `python3 -m unittest discover -s tests -v`
- Focused tests: `python3 -m unittest tests.test_api tests.test_runner tests.test_profiles -v`
- Arch HTTP dependency (requires approval for privileged installation): `sudo pacman -S python-httpx`

## Persistence
Profiles: `$XDG_CONFIG_HOME/llm-model-tester/profiles.json`, defaulting to `~/.config/llm-model-tester/profiles.json`; schema version 1. API keys are stored separately; measurement results are not persisted.

## Constraints
Do not commit API keys or user profile data. GUI validation requires a graphical desktop; persistent-key validation requires a working Secret Service. HTTP redirects are disabled in the UI client; environment proxy settings are respected. Never treat SSE chunks as exact tokens or estimate throughput when server token usage is absent.
