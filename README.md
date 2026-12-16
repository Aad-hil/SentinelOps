[![CI](https://github.com/Aad-hil/SentinelOps/actions/workflows/ci.yml/badge.svg)](https://github.com/Aad-hil/SentinelOps/actions/workflows/ci.yml)

# SentinelOps

**SentinelOps** is a Redshift-focused, evidence-led multi-agent incident investigation and safe recovery planning system.

It coordinates specialized agents to inspect operational evidence, retrieve relevant runbooks, rank competing Redshift failure hypotheses, critique and adjudicate the evidence, and prepare recovery proposals with safety checks and a human approval checkpoint.

> **Safety boundary:** SentinelOps does not execute production remediation. Potentially disruptive actions remain proposals for operator review.

## Scope: Amazon Redshift only

Amazon Redshift is the only supported incident domain. Direct dependencies are considered only when they affect a Redshift workload: Amazon S3, AWS Glue Data Catalog, IAM, KMS, VPC, and CloudWatch.

The active taxonomy contains twelve Redshift hypotheses:

| ID | Failure mode |
|---|---|
| RSH1 | WLM queue contention / workload concurrency |
| RSH2 | Inefficient SQL / query-plan regression |
| RSH3 | Compute capacity / cluster sizing pressure |
| RSH4 | COPY / UNLOAD data-loading bottleneck |
| RSH5 | Redshift Spectrum / external-data dependency |
| RSH6 | Table design, data skew, statistics, or maintenance |
| RSH7 | Storage pressure / query spill |
| RSH8 | IAM, KMS, or authorization failure |
| RSH9 | VPC connectivity / client connection path |
| RSH10 | Cluster health, maintenance, or infrastructure event |
| RSH11 | Data sharing producer/consumer issue |
| RSH12 | Unknown or compound Redshift failure |

RSH12 is an intentional fallback. SentinelOps should report insufficient evidence rather than force a diagnosis. Confidence is a heuristic ranking score, not a calibrated probability.

## Investigation flow

`Historical Memory → Supervisor ↔ Telemetry / Knowledge / Deployment / Root Cause / Critic / Adjudication / Recovery / Safety → Supervisor LLM Summary → Human Approval`

LangGraph coordinates the workflow and shared investigation state. Checkpointing supports resumable investigations and approval interrupts. The dashboard displays incident evidence, ranked hypotheses, recovery proposals, safety decisions, and recorded agent execution events.

## Run locally

Python 3.13 is required by `pyproject.toml`. Create and activate a virtual environment, install the project dependencies, then:

```powershell
Copy-Item .env.example .env
$env:SENTINELOPS_CHECKPOINT_BACKEND="memory"
python -m uvicorn app.api:app --reload
```

Open the dashboard at http://127.0.0.1:8000/ and API docs at http://127.0.0.1:8000/docs.

To enable LLM analysis, set `SENTINELOPS_LLM_ENABLED=true` and `GROQ_API_KEY` in `.env`. The Recovery Agent generates a short LLM advisory by default when LLMs are enabled; its structured plan remains deterministic so the Safety Agent can enforce fixed policies. Set `SENTINELOPS_RECOVERY_LLM_ENABLED=false` to skip that extra call. The local deterministic simulator and benchmark do not require an AWS account. All generated evidence is synthetic and must not be represented as live AWS telemetry.

## Investigate an incident

```http
POST /api/v1/investigations
Content-Type: application/json

{"incident_id":"RS-001"}
```

List available cases with `GET /api/v1/incidents`. The simulator provides RS-001 through RS-012.

For an investigation awaiting review:

```http
POST /api/v1/investigations/RS-001/approval
Content-Type: application/json

{"approved":true,"reviewer":"Demo Reviewer"}
```

Approval records the human decision; it does not execute AWS changes.

## Evaluate

```powershell
python -m evaluation.redshift_runner
```

The evaluator runs 12 deterministic Redshift scenarios and compares the ranked hypothesis with simulator labels only after candidate generation. It evaluates the hypothesis-ranking component, not end-to-end real-world diagnostic accuracy.

Run tests with:

```powershell
pytest
```

## Architecture and demo

- [Redshift domain scope](docs/redshift-domain.md)
- [Redshift demo guide](docs/demo.md)

## Limitations

- Scenarios and evidence are synthetic.
- No live Redshift/AWS telemetry is collected by the default local demo.
- Benchmark results do not establish production accuracy.
- Recovery steps are recommendations; production changes are not autonomously executed.
- The RSH1-RSH12 taxonomy is a candidate set, not an exhaustive representation of every possible Redshift failure.


## Redshift evaluation lab

The advanced Redshift branch has its own evaluation suite, corpus and dashboard view.
The 12 synthetic incident fixtures are not live AWS telemetry. Human approval
authorizes **handoff only**, including proposals with a blocked safety warning;
SentinelOps never executes recovery actions.

Run from the repository root in the activated Python 3.13 environment:

~~~powershell
python -m pytest
python -m evaluation.redshift_runner
python -m evaluation.redshift_suite
python -m evaluation.redshift_rag
~~~

The agent suite runs 12 incidents, 7 evidence/tool-failure controls and 7 human
approval controls. It measures task completion (including a valid pending
operator interrupt), top-1/top-3, observed ordered trajectory, tool selection,
arguments, execution, output correctness, duplicate and caller checks, evidence
reference integrity, recovery concept coverage, safety gate consistency, causal
support and approval compliance. Tool checks use an explicitly controlled empty
retriever, not semantic retrieval. Expected simulated tool errors must remain
visible and stop the graph before handoff. Recovery concept matches and causal
contracts are deterministic proxies, not semantic judge scores.

Reports default to evaluation_reports/redshift_agent_results.json and
evaluation_reports/redshift_rag_results.json. The dashboard's **Evaluation Lab**
reads them via GET /api/v1/evaluation; refresh after running the CLI. The
dashboard reports missing/invalid files instead of displaying fabricated scores.
A failing metric causes the agent/RAG CLI to return nonzero. No LLM inference or
cloud services are needed for the agent evaluation.

### LangSmith

Set LANGSMITH_API_KEY locally (never commit it), then:

~~~powershell
python -m evaluation.redshift_suite --langsmith
~~~

This publishes recorded actual graph outputs and per-case feedback in a
separate Redshift replay experiment. Its LangSmith request latency is replay
latency; the exported graph latency is the original measured latency.

### Redshift retrieval and triad

The new knowledge_redshift corpus consists of 12 short, synthetic advisory
runbooks and 24 development questions, with one primary labeled relevant source
per question. This is an initial development benchmark, not an independently
reviewed holdout. Precision ceilings are 1/3 and 1/5; the thresholds require 85%
of the ceiling. Recall requires 90%. The development-selected evaluation default uses MPNet dense top-five retrieval
followed by MiniLM-L12 relative-score filtering (margin 2.0). The dashboard
runtime remains opt-in baseline until independent holdout and answer quality
are validated. These evaluations use fresh in-memory Qdrant and
do not overwrite the dashboard's configured persistent index.

To compare baseline (no reranker):

~~~powershell
python -m evaluation.redshift_rag --baseline --export evaluation_reports/redshift_rag_baseline.json
~~~

To capture generated answers for semantic triad review, start Ollama and pull
the selected model, then:

~~~powershell
python -m evaluation.redshift_rag --generate-answers --model qwen2.5:3b
~~~

Inspect the default adaptive capture in
evaluation_reports/redshift_rag_adaptive_capture.json. Fill the accompanying
redshift_rag_adaptive_capture_review_template.json: reviewer identity, one boolean per
context (does it help answer the question?), answer relevance (does the response
address the question?), each factual claim and whether it is supported by the
retrieved text, and a written rationale. Review every case; do not infer semantic
scores from source labels. Then run:

~~~powershell
python -m evaluation.redshift_rag --capture evaluation_reports/redshift_rag_adaptive_capture.json --review evaluation_reports/redshift_rag_adaptive_capture_review_template.json
~~~

Capture hashes prevent accidentally scoring changed answers as reviewed.
Semantic metrics remain explicitly unmeasured until complete human review.
These reviews don't establish external factual accuracy or live production safety.

To use the separate Redshift corpus in the existing dashboard RAG path, select a
new Qdrant collection (not the old generic one), configure the same local model
for indexing and serving, and run:

~~~powershell
$env:SENTINELOPS_EMBEDDING_PROVIDER="local"
$env:SENTINELOPS_LOCAL_EMBEDDING_MODEL="sentence-transformers/all-mpnet-base-v2"
$env:QDRANT_COLLECTION="sentinelops_redshift_mpnet_v1"
python -m rag.indexer --knowledge-root knowledge_redshift
$env:SENTINELOPS_RAG_ENABLED="true"
python -m uvicorn app.api:app --reload
~~~

This legacy dense mode requires a running Qdrant service. Set
`SENTINELOPS_RAG_POLICY=dense` explicitly if switching back from adaptive mode.

### Opt-in adaptive Redshift dashboard retrieval

The selected development policy is available to the Knowledge Agent, including
streaming investigations. It builds a fresh in-memory Qdrant index from the
bundled synthetic Redshift runbooks with MPNet (768 dimensions, chunk size 900,
overlap 0), retrieves 20 candidates, keeps five unique dense-ranked sources,
then applies the MiniLM-L12 cross-encoder gap of 2 and dual-ranking rescue gap
of 5. It ignores the legacy external Qdrant and embedding settings for this
mode. No AWS credentials or Qdrant server are needed for retrieval; first use
downloads model weights, and restart rebuilds the index.

~~~powershell
$env:SENTINELOPS_RAG_ENABLED="true"
$env:SENTINELOPS_RAG_POLICY="redshift-adaptive-v1"
$env:SENTINELOPS_CHECKPOINT_BACKEND="memory"
python -m uvicorn app.api:app
~~~

Use memory only for a disposable demo (saved investigations disappear on restart);
keep PostgreSQL for persistence. Open http://127.0.0.1:8000 and investigate a
fresh incident. Evidence Explorer shows the retained count, dense and retained
ranks, raw reranker scores and model details; saved old results are not
retroactively re-retrieved. Initialization failure is surfaced, not silently
replaced by keyword matches. RAG-disabled mode continues using keyword references.

Same retrieval policy does not mean the graph's incident-specific LLM output has
the standalone QA benchmark's semantic scores. The QA prompt/model are not
forced onto the supervisor, critic, or recovery agents. Answer relevance failed
on development (87.50%) and assistant-authored held-out questions (75.00%).
These are synthetic runbooks and synthetic telemetry, not live Redshift;
human approval and the existing safety gate remain mandatory.

### Context budget diagnostics

The default adaptive evaluation preserves existing fixed-k gate scores on the
original candidate pool and measures retained primary-source recall separately.
Recall@1/2/3/5 and actual returned labeled precision (macro and micro), average
context count and reduction are diagnostic only. Labeled precision is not the
reviewed semantic context relevance. The old full reranker can be run with
`--rerank`; `--baseline` retrieves unfiltered dense top-five. Explicit
`--baseline --context-margin 2.0` still works.

Rescore an existing filtered capture without inference (does not add semantic
review scores):

~~~powershell
python -m evaluation.redshift_rag --score-capture --capture evaluation_reports/redshift_rag_filtered_capture.json
~~~

Review an already captured answer set with the matching `--capture` and
`--review` files. The current semantic audit hashes and thresholds are unchanged.

### Evidence-grounded generation comparison

The evidence-v2 prompt asks for concise, question-specific checks, exact source
citations and advisory-only recovery language. The old prompt remains available
with `--prompt-version legacy`. To isolate prompt quality from retrieval, reuse
the original filtered capture without invoking the embedding or reranking models:

~~~powershell
python -m evaluation.redshift_rag --regenerate-from evaluation_reports/redshift_rag_filtered_capture.json --model qwen2.5:3b --prompt-version evidence-v2 --capture evaluation_reports/redshift_rag_prompt_v2_capture.json --export evaluation_reports/redshift_rag_prompt_v2_results.json
~~~

This generates fresh answers and review hashes. It does not carry forward old
semantic verdicts. Citation metadata tracks references to sources not in the
retained context; citation presence alone does not prove faithfulness.

### Development experiment: dual-ranking rescue and focused generation

This opt-in context policy keeps the normal cross-encoder gap of 2.0 and
rescues candidates appearing in both dense top-two and cross-encoder top-two
within a wider gap of 5.0. The gap was chosen after inspecting the development
failures, not on an independent holdout. The evidence-v3 prompt also emphasizes
comparative questions and review-before-remediation language. Defaults are unchanged;
this combined experiment is not an isolated prompt comparison.

~~~powershell
python -m evaluation.redshift_rag --baseline --context-margin 2 --context-rescue-margin 5 --generate-answers --model qwen2.5:3b --prompt-version evidence-v3 --capture evaluation_reports/redshift_rag_rescue_v3_capture.json --export evaluation_reports/redshift_rag_rescue_v3_results.json
~~~

The new capture needs its own semantic review; prior review hashes cannot be reused.

### Optional bounded answer self-validation

Reuse the original 3B draft capture and exact contexts; check every draft with
the same model, revise once only if needed, and recheck the revision. Keep
unresolved or malformed cases visible with the original draft; do not treat
the self-check as a safety gate or independent evaluator. Record the original
draft, checks, candidate, status, call count and check/correction duration.
No reference labels enter the inference prompts. A separate semantic review is
required even for answers the model accepts.

~~~powershell
python -m evaluation.redshift_rag --validate-from evaluation_reports/redshift_rag_rescue_v3_capture.json --model qwen2.5:3b --prompt-version evidence-v3 --capture evaluation_reports/redshift_rag_validated_3b_capture.json --export evaluation_reports/redshift_rag_validated_3b_results.json
~~~

### Frozen held-out Redshift question benchmark

24 new questions (two per runbook) in redshift_retrieval_holdout_cases.json,
with primary source and predeclared answer evidence criteria. Assistant-authored,
not an independently authored dataset; same synthetic corpus as development.
Do not tune the frozen configuration on this split or call this live validation.
Review criteria are reference-only and never enter inference. All existing
thresholds remain unchanged. Keep the first capture and conduct a fresh semantic
review before declaring pass/fail for the full suite.

~~~powershell
$env:SENTINELOPS_LLM_MAX_TOKENS="180"
$env:SENTINELOPS_LLM_CONTEXT="3072"
$env:SENTINELOPS_LLM_TIMEOUT="300"
python -m evaluation.redshift_rag --dataset holdout --baseline --context-margin 2 --context-rescue-margin 5 --generate-answers --model qwen2.5:3b --prompt-version evidence-v3
~~~

Replay uses --dataset holdout --review with the corresponding reviewed capture.
The development default and original captures are unaffected.

### Development experiment: evidence-first extractive answer

Use an LLM to select exact sentence IDs from retrieved runbooks, followed by
deterministic cited assembly (no free-text synthesis). This preserves selected
wording and avoids paraphrased inventions, but selecting incomplete or irrelevant
sentences can still fail relevance and safety review. Invalid JSON or unknown IDs
retain the original paired answer, with an explicit fallback status. Empty valid
selection abstains. No gold labels enter inference. This intentionally runs only
on the development capture; the first holdout is frozen and must not be retuned.

~~~powershell
python -m evaluation.redshift_rag --evidence-first --regenerate-from evaluation_reports/redshift_rag_rescue_v3_capture.json --model qwen2.5:3b --prompt-version evidence-v3 --capture evaluation_reports/redshift_rag_evidence_first_capture.json --export evaluation_reports/redshift_rag_evidence_first_results.json
~~~

The result requires a new semantic review. Do not treat verbatim source text or
a successful selection as proof that the answer is complete or appropriate.

### Final development experiment: runbook-first synthesis

Select up to three complete runbooks from the original retained contexts, or
skip selection when only one is retained. Then generate a focused answer with
the full selected text, not a sentence subset or document dump. Invalid selection,
missing synthesis or citations outside selected sources retain the paired original
answer with an explicit fallback. Empty valid selection abstains. No reference
labels enter prompts. Report selection recall, calls and timing separately;
the original retention metrics are unchanged. This is a development-only
experiment and requires fresh semantic review.

~~~powershell
python -m evaluation.redshift_rag --runbook-first --regenerate-from evaluation_reports/redshift_rag_rescue_v3_capture.json --model qwen2.5:3b --prompt-version evidence-v3 --capture evaluation_reports/redshift_rag_runbook_first_capture.json --export evaluation_reports/redshift_rag_runbook_first_results.json
~~~
