# Domain Docs

This repo uses a single-context layout.

## Before exploring, read these

- `GLOSSARY.md` at the repo root.
- Relevant decisions under `docs/adr/`.

If these files do not exist, proceed silently. Do not flag their absence or suggest creating them upfront. The `/domain-modeling` skill (also reached through `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions are resolved.

## File structure

- `GLOSSARY.md`: shared domain vocabulary.
- `docs/adr/`: architecture decision records.
- `llm_model_tester/`: application source.
- `tests/`: automated tests.

## Use the glossary's vocabulary

When naming domain concepts in issues, proposals, hypotheses, and tests, use the terms defined in `GLOSSARY.md`, not synonyms the glossary avoids. If a required concept is missing, reconsider the term or note the genuine gap for `/domain-modeling`.

## Flag ADR conflicts

Surface contradictions with an existing ADR explicitly rather than silently overriding the decision. Identify the ADR and explain why reopening it is warranted.
