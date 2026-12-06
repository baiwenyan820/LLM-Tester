# Product Context

## Problem
Model users need to compare perceived streaming responsiveness across models exposed by an OpenAI-compatible endpoint, rather than relying only on total request time. They may also want evidence about which model family an endpoint actually serves; fingerprint detection ranks endpoint outputs against a reference bank, but the ranking is relative and is not proof of identity.

## User workflows
1. Create or select a named endpoint profile, enter its base URL and API key, then fetch models.
2. Filter and select models; set a prompt, token limit, repeat count, usage reporting, and timeout settings for a latency comparison.
3. Start the comparison, watch progress, and stop if needed.
4. Compare per-model summaries and inspect individual runs, generated content, reasoning, and errors.
5. Select `Fingerprint detection`, choose rounds and a per-response timeout, and start the detector with the selected profile and models. A nonempty API key is required.
6. Watch per-model detection progress, inspect the latest candidate and confidence, and open each round's full ranking, evidence, and errors. Stop to keep completed models.
7. Choose `Reasoning controls` and test every selected model. Catalog annotations are advisory; unknown support is exploratory. Optionally edit scoped controls or reset to automatic; no source note is required. Inspect independent off/on evidence and retained request failures; later probes continue unless stopped or cancelled.
8. Reopen saved profiles and control overrides in a later session; previous results are not retained.
