# Root-cause faithfulness

SentinelOps currently returns structured, rule-scored hypotheses and an
adjudication, not a free-form LLM-generated RAG answer. This benchmark scores
the selected hypothesis statement exactly as presented by the investigation
graph, including cases where the statement is marked a candidate. It does
not change the hypothesis, confidence, recovery plan, or production pipeline.
The production hypothesis statements explicitly describe candidate explanations,
not confirmed causal conclusions. Confidence and ranking are heuristic evidence
scores; they are not proof of a causal relationship.

## Test case construction

Run the existing 15 synthetic benchmark incidents through the investigation
graph with no checkpointer or external incident memory.

- **Input:** incident title and description.
- **Actual output:** the adjudicated hypothesis's statement, not a reference
  answer or the evaluator's expected hypothesis ID.
- **Retrieval context:** the incident-specific observations actually collected
  by the telemetry and deployment agents: metric values, logs, traces,
  warning and recovery logs, deployments and change observations, with source
  and time. Incident-scoped metrics from dependency services are included,
  not just metrics from the service that raised the incident.

Do not evaluate against the benchmark ground truth, the incident narrative
(which may itself describe the cause in these synthetic cases), generic
knowledge runbooks, historical incident analogies, or agent-authored
conclusions as proof of this specific incident. No retrieved knowledge
source ID or confidence score is sufficient to establish factual causation.
This dry run does not connect to the production RAG index or AWS.

## Metric and acceptance criteria

Use DeepEval 4.3.7's `FaithfulnessMetric` with an explicit local Ollama
model (default `qwen2.5:7b`, loopback server, temperature 0). Enable
`penalize_ambiguous_claims=True` so unsupported/borderline claims do not
receive credit. The metric extracts factual claims, checks them against
the observed evidence, and returns the proportion supported. We validate
that its score matches the extracted yes/no/borderline verdicts.
Incident-specific judge prompts preserve the original causal relationship and
certainty during claim extraction and require affirmative evidence for a
supported verdict.
Temporal sequence, correlation and a lack of contradictions are insufficient
for definite causation. A tentative explanation still requires affirmative
incident-specific support for the proposed trigger, effect, and link. Mere
hedging is not a way to earn credit; a supported candidate is not a confirmed
root cause.

### CPU-friendly evaluation

The evaluator uses two local inference calls per case (claim extraction and
claim verdicts), rather than asking the LLM to reproduce all observations and
then generate a separate score explanation. The recorded observations are
passed directly to DeepEval's verdict step; repetitive metric series are
losslessly grouped with every original timestamp and value retained. The JSON
export includes the original uncompressed observations. Per-claim reasons are
kept, and the aggregate reason is computed without another model call. Ollama
outputs are capped at 512 tokens per call; malformed/truncated responses cannot
pass. These changes reduce inference work, not the acceptance criteria.
The pinned DeepEval integration test checks that only the two required model
calls occur.

| Metric | Gate |
|---|---|
| Mean incident faithfulness (macro) | >= 0.90 |
| Unsupported/borderline root-cause claims | 0 |

Since the evaluated output is the leading root-cause statement, treat all
its factual claims as critical. The second gate is deliberately stricter
than the mean. Pooled (micro) claim support is also reported.
Missing observed evidence earns zero, incomplete or malformed judge results
cannot pass. Each run first checks seven calibration examples: an explicitly
supported reading, a contradictory reading, an unsupported claim, and a
causation claim backed only by temporal correlation, plus a causal claim
established by a controlled replay and reversal. Two additional controls
check a supported tentative hypothesis and an unsupported tentative hypothesis.
Failure of these
controls aborts scoring rather than silently switching judges.

The score depends on the judge's claim extraction and semantic assessment.
Seven controls are a sanity check, not proof that the judge is reliable on
every incident. Review the exported observations and unsupported claims
manually, especially causal conclusions. This measures grounding against
collected evidence, not real-world incident causation or ground-truth
hypothesis accuracy. Recall, retrieval scores and the existing incident
benchmark remain independent tests.

## Local setup

Install [Ollama for Windows](https://ollama.com/download/windows) and ensure
the local server is running. From an activated SentinelOps virtual environment:

```powershell
python -m pip install -e ".[faithfulness]"
ollama pull qwen2.5:7b
```

The judge requires a one-time model download (approximately 4.7 GB) and
local inference resources. No OpenAI, AWS, or external judging account is
required. A weaker or different model may produce different judgments;
record its name and require the same calibration controls. If CPU inference
remains too slow, try a smaller local judge with `--judge-model qwen2.5:3b`
after pulling it; do not use its benchmark scores if calibration fails.

## Run

Start with a single incident to verify the setup:

```powershell
python -m evaluation.faithfulness --incident-id INC-002 --export faithfulness_smoke.json
```

Then evaluate all 15 incidents:

```powershell
python -m evaluation.faithfulness --export faithfulness_results.json
```

The report includes the judge, scope, actual hypothesis, observation texts,
claim verdicts and reasons. The command returns 0 if both gates pass, 1 for
a completed run with a failed gate, and 2 for an incomplete run (including
failed judge calibration or connection). A single-incident run is only a
smoke test, not the full benchmark. The Python tests exercise the data
contract and metric integration with fake local judge outputs; they never
require a running Ollama server.

## Offline evidence review (no model inference)

The local Qwen judge passed the definite-cause controls but failed the
supported-tentative-hypothesis control. Do not report its incomplete run as an
automated faithfulness score. For this small synthetic corpus, an independent
reviewer can label the actual claims and then reproduce the arithmetic without
Ollama, DeepEval or external API calls:

```powershell
python -m evaluation.faithfulness_review --export faithfulness_review_results.json
```

`evaluation/faithfulness_review.json` contains a **follow-up ChatGPT-assisted
development review**, not independent human gold labels and not a calibrated DeepEval
result. It records 33 atomic claims across 15 incidents, with exact observation
references and rationales. The review judges tentative statements at their
stated certainty: affirmative case-specific support for the trigger, effect
and proposed linkage is required. A guess with no affirmative evidence remains
borderline; a disjunction can be supported by a documented alternative, not by
inventing evidence for all alternatives. A definite causal statement still
requires affirmative evidence of causation. Neither a supported candidate nor
a high confidence score establishes real-world causality.

Development comparison: the initial review (commit `3dbe365`) scored 28/34
supported claims, macro 0.861, and six unsupported claims. The follow-up
review of revised candidate statements scores 33/33 supported claims,
macro 1.000, and zero unsupported claims. This is a same-benchmark,
assistant-reviewed result after addressing the identified failure modes,
not independent evidence of generalization. No benchmark observations,
gold incident labels, or scoring gates were changed. Candidate statements
avoid inferring timeouts from ERROR spans, peak workload from latency,
query amplification from query duration, or stale data from replication
lag alone. Automated judge calibration and independent review remain
pending.

The scorer validates the current investigation output and evidence against the
reviewed snapshot fingerprint, and validates every evidence reference. It
rejects stale, incomplete or malformed reviews. The same macro >= 0.90 and
zero unsupported/borderline gates apply. It replays saved judgments; it does
not independently assess the meaning of new statements. To create a fresh
worksheet when the graph changes (or for an independent human review):

```powershell
python -m evaluation.faithfulness_review --prepare faithfulness_worksheet.json
```

Review each original statement and its observed evidence, supply a named
reviewer and `review_status: "human-reviewed"` only after actual human review,
then fill each claim with its text, `yes`/`no`/`borderline` verdict, reason and
exact `evidence_refs` copied from the observations. Do not edit snapshot digests
to reuse stale labels. Run the reviewed worksheet with
`--review-file faithfulness_worksheet.json`. Exit codes: 0 = gates pass,
1 = completed review with failed gates, 2 = incomplete or stale review.
Keep the automated judge as a separate, optional experiment.
