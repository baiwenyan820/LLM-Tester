# LLM Model Tester

The language of comparing the streaming responsiveness of chat models exposed by OpenAI-compatible endpoints, together with the separate fingerprint detection and reasoning-control check workflows. A comparison measures responsiveness, not answer quality or parallel-load capacity.

## Language

### Connections and models

**Endpoint**:
An API location offering model discovery and streaming chat responses over Chat Completions or Responses; it may be local or remote.
_Avoid_: Provider (when referring to the API location rather than its operator)

**Endpoint profile**:
A named connection choice identifying an endpoint and the protocol used with it, with an optional associated API key. Two profiles may refer to the same endpoint without being the same profile.
_Avoid_: Account, provider, model configuration

**Protocol**:
The request and streaming-response shape used for an endpoint profile's requests: Chat Completions or Responses. It is chosen per profile because an endpoint may accept only one, and the model list does not identify it.
_Avoid_: API type, compatibility mode

**Model**:
A chat model identified by the model ID advertised by the selected endpoint. The same ID at another endpoint does not establish that it is the same model offering.
_Avoid_: Endpoint, profile

**Selected models**:
The endpoint models checked for the next test, including checked models hidden by the current filter. Start's footer summarizes this scope; its tooltip and accessible description give the full names.
_Avoid_: Shown models, fetched models

**Shown models**:
The fetched endpoint models visible under the current filter, whether selected or not. Bulk selection and clearing apply only to these models.
_Avoid_: Selected models, all available models

### Comparisons and results

**Comparison**:
A sequential set of runs across selected models at one endpoint, sharing a prompt, token limit, repeat count, and measurement settings. Each repetition visits every selected model before the next repetition begins.
_Avoid_: Run (for the whole comparison), quality evaluation, load test

**Last configuration**:
The selected endpoint profile and test settings restored when the application restarts; API keys and results are not part of it.
_Avoid_: Session, saved results

**Original test settings**:
The endpoint profile, models, and measurement, detection, or reasoning-control inputs associated with a result set, fixed when that test starts. They are distinct from the editable last configuration, contain no API key, and last only for the current session.
_Avoid_: Last configuration, saved results

**Result report**:
A shareable summary of one workflow's session results, associated with its original test settings and evidence limits; it is not saved application state. Full prompts, generated text, raw endpoint metadata, and API keys are outside its scope.
_Avoid_: Saved results, raw evidence dump, identity proof

**Run**:
One measured streaming chat request to one model within a comparison. Repeating a request creates another run even when the model and prompt are unchanged.
_Avoid_: Comparison, session

**Run result**:
The outcome of an attempted run, including available measurements, content, reasoning, and error information. A result may be successful, failed, or cancelled; success describes the measurement outcome, not the quality of the answer.
_Avoid_: Score, successful response (for results in general)

**Model summary**:
A per-model view of a comparison showing attempted and successful run counts, with median measurements from successful runs. Each median excludes missing values, and an unavailable measurement is not zero.
_Avoid_: Average (when referring to these medians), quality score

**Content**:
The model's streamed answer text, distinct from any separately reported reasoning text.
_Avoid_: Reasoning, complete response (when referring only to answer text)

**Reasoning**:
Text explicitly reported by the endpoint as reasoning, separate from answer content. It is observed output, not evidence of access to the model's complete internal thought process.
_Avoid_: Content, internal thoughts

### Reasoning controls

**Reasoning-control check**:
A separate workflow checking a selected endpoint model's off/on reasoning controls, optionally through a multi-variant Parameter sweep, not a speed Comparison or Fingerprint detection. Catalog support is advisory; unknown and reasoning-only models remain testable.
_Avoid_: Reasoning compliance proof, model-quality benchmark

**Control variant**:
One exact disabling request paired with its matching enabling request. Different payload pairs are different variants; request acceptance and reasoning evidence belong to the variant, not the model name alone.
_Avoid_: Model capability, interchangeable dialect

**Configured control**:
The exact off/on control variant selected before a reasoning-control check. It is the primary control for that check, not proof of support.
_Avoid_: Best variant, verified control

**Exploratory control**:
An additional control variant tested for a selected model. Its inclusion is not a provider-supported capability claim.
_Avoid_: Provider-supported control, model-wide verdict

**Parameter sweep**:
One reasoning-control check trying multiple control variants for the same selected endpoint model and protocol.
_Avoid_: Effort-magnitude benchmark, arbitrary parameter guessing

**Request acceptance**:
Whether the endpoint accepted an attempted request, separate from whether its reasoning control was honored. A rejection does not identify which field caused it.
_Avoid_: Off observed, verified control

**Reasoning off**:
An explicit request to disable reasoning; low/minimal effort is not off.
_Avoid_: Low effort, hidden reasoning

**Reasoning effort**:
A positive requested amount of reasoning; a positive setting does not itself prove reasoning occurred.
_Avoid_: Observed reasoning, reasoning off

**Advertised capability**:
An endpoint-metadata claim tied to a particular model and protocol, separate from catalog support and observed behavior. It guides control choices but does not determine whether a model can be tested.
_Avoid_: Verified capability, model-family inference

**Provider claim**:
A statement from an endpoint operator about a particular model and protocol's reasoning control. It is not observed test evidence or a prerequisite for testing.
_Avoid_: Test result, verified support

**Reasoning-control catalog**:
A reviewed, bundled snapshot of source-backed reasoning-control knowledge for exact model IDs and explicit aliases. It is advisory and separate from endpoint availability and runtime evidence.
_Avoid_: Live model registry, verified gateway behavior

**Catalog support**:
The catalog's classification of an exact model as off-capable, reasoning-only, or partial-off, with any documented conditions. It is not a verdict on a gateway's behavior.
_Avoid_: Test result, request acceptance

**Unknown support**:
No exact catalog entry matches the selected ID or explicit alias. The model can still receive an exploratory check; unknown does not mean unsupported.
_Avoid_: Reasoning-only, unavailable

**Model alias**:
An explicitly recorded alternative identifier for a catalog model. A similar name or unrecorded suffix is not an alias.
_Avoid_: Family guess, gateway identity proof

**Candidate control**:
A protocol-valid off/on pair offered for testing without a catalog-documented pair or usable endpoint metadata. Acceptance alone does not establish that it disables reasoning.
_Avoid_: Documented control, verified control

**Control override**:
A user's saved off/on pair for one exact profile, endpoint, protocol, and model. It chooses request controls, not support or evidence; resetting returns to automatic choices.
_Avoid_: Capability declaration, provider claim

**Support disagreement**:
A difference or ambiguity between endpoint metadata and catalog reasoning support. It is retained as advisory context, not a reason to suppress valid probes.
_Avoid_: Validation error, failed test

**Request failure**:
A failed attempted reasoning probe whose response and error remain evidence for that exact slot. Later planned probes still run unless the user stops the check or it is cancelled.
_Avoid_: Skipped probe, unsupported control

**Observed reasoning**:
Reasoning-specific response evidence, distinct from answer text and from the request's selected effort.
_Avoid_: Internal thoughts, requested effort

**Reasoning-token count**:
The endpoint-reported number of tokens used for reasoning in one response. An omitted count is unavailable, not zero.
_Avoid_: Completion token count, locally estimated reasoning

**Inconclusive**:
Insufficient or incomplete evidence, never a synonym for unsupported.
_Avoid_: Unsupported, off observed

### Responsiveness measurements

**First-byte latency**:
Elapsed time from the start of a run's request to receipt of the first non-empty response-body bytes. Those bytes need not contain answer or reasoning text.
_Avoid_: Time to first text, time to first token

**Time to first text (TTFT)**:
Elapsed time from the start of a run's request to the first non-empty content or reasoning text. Reasoning arriving before answer content therefore determines TTFT.
_Avoid_: Time to first token, time to first answer

**Total duration**:
Elapsed time from the start of a run's request until measurement ends, including the initial wait and streaming period. Failed and cancelled runs also have a total duration.
_Avoid_: Generation time, decode duration

**Completion token count**:
The endpoint-reported number of completion tokens for a run, when available. It is not a locally inferred count of words, text events, or response chunks.
_Avoid_: Word count, chunk count

**Token throughput**:
Completion token count divided by total duration, expressed as tokens per second. It is unavailable when the endpoint does not report a completion token count.
_Avoid_: Decode throughput, stream-event rate

**Decode throughput**:
Completion token count divided by the time from first text until measurement ends, expressed as tokens per second. It is unavailable without a completion token count, first-text measurement, and positive interval.
_Avoid_: Token throughput, exact token-generation rate

**Stream gap**:
The observed interval between consecutive text-bearing events, whether they contain content or reasoning. A stream gap is not an interval between individual tokens.
_Avoid_: Token latency, inter-token gap

**Stream-gap statistics**:
The median (p50), 95th percentile (p95), and maximum stream gap within a run; no gaps means these statistics are unavailable. A model summary's gap p95 is the median of successful runs' individual p95 values, not a percentile pooled across runs.
_Avoid_: Token timing statistics, pooled gap p95 (for the model summary)

### Fingerprint detection

**Fingerprint detection**:
A separate workflow that asks the selected endpoint to generate number sequences and ranks the observed outputs against a fixed fingerprint library. Fingerprint detection is not a Comparison and does not measure streaming responsiveness.
_Avoid_: Comparison, model verification, identity proof

**Detection round**:
One group of three sequential number-generation prompts sent by the detector and scored together. A model's detection may contain several rounds; progress and reports arrive per model, not per round.
_Avoid_: Run, comparison repetition

**Requested rounds**:
The number of detection rounds requested for each selected model when the test starts. `Rounds requested` is an input, not a count of successful rankings.
_Avoid_: Scored rounds, completed rankings

**Scored rounds**:
The returned detection rounds that produced a candidate ranking, whether complete, partial, or uncalibrated. This count may be lower than requested rounds after unsuccessful work or an interruption.
_Avoid_: Requested rounds, successful detections

**Detector candidate**:
An entry in a scored round's returned ranking, carrying a fingerprint-library model identifier, display name, family name, score, and optional probability. A candidate is not the selected endpoint model, and its presence does not establish that the endpoint serves that model.
_Avoid_: Model, endpoint profile

**Confidence**:
The calibrated closed-set probability of the top detector candidate within the fingerprint library. It appears as the table's `Probability within library` column, read in full as “Probability within the fingerprint library”, and is present only when three valid samples produced a calibrated ranking. It is not a general probability that the upstream model's identity is known.
_Avoid_: Accuracy, identity proof, evidence status

**Fingerprint library**:
The detector's fixed set of known model fingerprints used to rank observed outputs. A candidate's rank or probability is relative to the models represented in this library; a missing family or low score is not proof that the endpoint is not that family, and a ranking does not verify its identity.
_Avoid_: Ground truth, model registry

**Reference bank**:
The detector's technical synonym for the fingerprint library, not a separate collection or concept.
_Avoid_: Fingerprint library (when quoting detector terminology)

**Evidence status**:
A description of whether a candidate ranking is complete, partial, uncalibrated, unavailable, or unusable. A complete ranking is complete for its scored round, even when fewer than all requested rounds scored. It is distinct from candidate probability and execution outcomes such as Failed or Stopped; retained scored evidence can coexist with a later execution failure.
_Avoid_: Confidence, probability, execution outcome

**Execution outcome**:
The terminal status of a selected endpoint model's requested work: `Finished`, `Finished with errors`, `Stopped`, or `Not run`. It describes what happened during execution, not whether fingerprint evidence is valid or whether a candidate is correct.
_Avoid_: Evidence status, confidence, identity result

**Queue history**:
The per-model record of execution outcomes and completion details retained after a comparison, detection, or reasoning-control queue reaches a terminal state. It remains available for reviewing errors, stops, and unrun models without duplicating the result table's evidence or measurements.
_Avoid_: Evidence result, model verification
