# LLM Model Tester

A small GTK4 desktop tool for comparing streaming latencies of OpenAI-compatible
chat models. Profiles (name and base URL) are saved to
`$XDG_CONFIG_HOME/llm-model-tester/profiles.json`; API keys are stored in the
desktop Secret Service. Test results exist only for the current session.

## Requirements

- Python 3.10+ with PyGObject and GTK 4
- `python-httpx` (Arch Linux: `sudo pacman -S python-httpx`)
- A Secret Service provider for persistent keys (otherwise keys last only for
  the session)

## Run

From this directory:

```bash
python3 -m llm_model_tester
```

## Test

```bash
python3 -m unittest discover -s tests -v
```
