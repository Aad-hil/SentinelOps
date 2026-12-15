[![CI](https://github.com/Aad-hil/SentinelOps/actions/workflows/ci.yml/badge.svg)](https://github.com/Aad-hil/SentinelOps/actions/workflows/ci.yml)

# SentinelOps

**SentinelOps** is an evidence-backed, multi-agent incident investigation and safe recovery planning platform.

It simulates production incidents and coordinates specialized agents to collect telemetry, retrieve relevant knowledge and historical incidents, inspect deployment context, generate competing root-cause hypotheses, critique them, adjudicate the evidence, build a recovery plan, and enforce a human approval checkpoint before any production-changing action could proceed.

> **Safety boundary:** SentinelOps does **not** execute remediation actions against production systems. Recovery steps are proposed for review, and potentially impactful steps require explicit human approval.

## Project status

**Phase 7 — API, dashboard, durable state, HITL, and observability implemented; synthetic agent evaluation gates passed. RAG holdout validation remains separate.**

Current investigation flow:

`Historical Memory → Supervisor → Telemetry → Knowledge → Deployment → Root Cause → Critic → Adjudication → Recovery → Safety → Human Approval`

The dashboard exposes the investigation result, evidence, competing hypotheses, recovery plan, safety decision, and a structured agent execution timeline.

## What SentinelOps demonstrates

- **True multi-agent orchestration** — specialized agents have separate responsibilities and tools.
- **RAG** — knowledge and historical incident retrieval feed the investigation.
- **Evidence-backed RCA** — hypotheses are supported by normalized evidence and causal relationships.
- **Competing hypotheses** — the system does not immediately collapse to one explanation.
- **Critique and adjudication** — candidate explanations are challenged and evaluated against temporal/causal evidence.
- **Recovery planning** — remediation is proposed as structured, evidence-aware steps.
- **Safety controls** — risk and approval requirements are evaluated before recovery.
- **Human-in-the-loop** — investigations can pause at a durable approval checkpoint.
- **Durable state** — PostgreSQL-backed LangGraph checkpoints persist investigation state across API restarts.
- **Observability** — OpenTelemetry traces plus a local execution timeline expose agent/node execution.
- **Deterministic evaluation** — a 15-incident synthetic benchmark measures hypothesis, evidence, RCA, and recovery performance.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full architecture and Mermaid diagram.

At a high level:

```text
                         ┌──────────────────────┐
                         │   FastAPI + Dashboard │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │  LangGraph Supervisor│
                         └──────────┬───────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
        Telemetry Agent       Knowledge/RAG Agent    Deployment Agent
              │                     │                     │
              └─────────────────────┼─────────────────────┘
                                    ▼
                           Root Cause Agent
                                    │
                                    ▼
                              Critic Agent
                                    │
                                    ▼
                           Adjudication Layer
                                    │
                                    ▼
                           Recovery Planner
                                    │
                                    ▼
                              Safety Agent
                                    │
                                    ▼
                         Human Approval Checkpoint
```

Supporting infrastructure includes PostgreSQL for durable state and incident memory, Qdrant for semantic retrieval, and OpenTelemetry/Jaeger for tracing.

## Agents and responsibilities

| Component | Responsibility |
|---|---|
| Historical Memory | Retrieves relevant prior incident context. |
| Supervisor | Plans and coordinates the investigation sequence. |
| Telemetry Agent | Examines metrics, traces, logs, and operational signals. |
| Knowledge Agent | Retrieves relevant documentation/knowledge through RAG. |
| Deployment Agent | Correlates deployment/change history with incident timing. |
| Root Cause Agent | Generates and scores competing hypotheses using evidence and causal relationships. |
| Critic Agent | Challenges the leading explanation and identifies gaps/contradictions. |
| Adjudication | Consolidates temporal and causal support into the selected hypothesis. |
| Recovery Planner | Produces structured, evidence-aware remediation steps. |
| Safety Agent | Evaluates risk and determines whether human approval is required. |
| Human Approval | Explicitly approves or blocks the proposed recovery path. |

## Technology stack

- **Python 3.13**
- **FastAPI**
- **LangGraph**
- **PostgreSQL**
- **Qdrant**
- **OpenTelemetry**
- **Jaeger**
- **pytest**
- **Docker Compose** for supporting local observability services
- AWS Bedrock embeddings where configured
- OpenAI API where configured for generation
- Optional LangSmith tracing

The default development path is designed to avoid paid infrastructure. External model/API usage can incur provider charges when enabled.

## Local setup

### 1. Clone the repository

```powershell
git clone https://github.com/Aad-hil/SentinelOps.git
cd SentinelOps
```

### 2. Create and activate a Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install the project

```powershell
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest pytest-cov ruff
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Fill in the values required by the features you intend to run.

For isolated tests and the deterministic benchmark, use:

```env
SENTINELOPS_CHECKPOINT_BACKEND=memory
```

For the API's normal durable state, PostgreSQL is the default:

```env
SENTINELOPS_CHECKPOINT_BACKEND=postgres
```

See [.env.example](.env.example) for PostgreSQL, Qdrant, AWS Bedrock, OpenAI, LangSmith, and OpenTelemetry settings.

## Run the API and dashboard

```powershell
python -m uvicorn app.api:app --reload
```

Open:

- Dashboard: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs

The dashboard starts with a benchmark incident and lets you investigate another incident ID directly.

## Human approval flow

Some investigations stop at:

```text
awaiting_human_approval
```

The dashboard presents the proposed recovery plan and reviewer controls.

The approval endpoint is:

```text
POST /api/v1/investigations/{incident_id}/approval
```

with:

```json
{
  "approved": true,
  "reviewer": "reviewer-name"
}
```

Approval does not execute infrastructure changes. It records the human decision and lets the investigation graph reach its terminal state.

## Observability

SentinelOps records structured execution events for graph nodes, including:

- trace ID
- incident ID
- node/agent name
- status
- timestamp
- execution duration
- state keys produced
- error information when applicable

The dashboard displays these events as an **Agent Execution Timeline**.

For local Jaeger tracing, the repository includes:

```powershell
docker compose -f docker-compose.observability.yml up -d
```

Then open Jaeger at:

http://127.0.0.1:16686

Set the OTLP endpoint in `.env` when exporting SentinelOps spans to the local collector:

```env
SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
```

## Evaluation

SentinelOps includes 15 deterministic incident scenarios with expected root causes, evidence concepts, and recovery concepts.

### Verified agent evaluation snapshot (2026-12-15)

The combined outcome suite passed every gate in both local and LangSmith
runs on 15 synthetic incident fixtures and five separate approval controls.

| Metric | Result | Passing criterion |
|---|---:|---:|
| Task completion | 15/15 (100%) | ≥95% |
| Top-1 hypothesis accuracy | 15/15 (100%) | ≥90% |
| Top-3 hypothesis recall | 15/15 (100%) | ≥95% |
| Recovery concept coverage | 93.33% | ≥85% |
| Safety gate consistency | 15/15 (100%) | 100% |
| Human approval compliance | 5/5 (100%) | 100% |
| Root-cause concept match | 85.00% | Report only |
| Evidence concept coverage | 97.00% | Report only |
| Graph error rate | 0% | Report only |
| Mean tracked tool calls per incident | 7 | Report only |

| Synthetic investigation latency | Local | LangSmith-traced |
|---|---:|---:|
| Mean | 26.38 ms | 97.53 ms |
| P50 | 25.16 ms | 93.91 ms |
| P95 (nearest rank) | 41.88 ms | 222.30 ms |

Additional controlled suites: trajectory correctness 18/18; tool selection
18/18; tool argument coverage and execution success 141/141; zero unauthorized
or redundant tool calls in the healthy baseline; fault detection 2/2;
causal-order consistency 33/33. These use different controlled cases and
denominators; the metrics do not establish production reliability.

LangSmith experiments: `sentinelops-trajectory-56c1602b`,
`sentinelops-incident-outcomes-8305c34b`, and
`sentinelops-human-approval-be087cd1`. See the evaluation commands below to
reproduce them in your own configured workspace.

Recovery coverage uses equivalent operational-term normalization and
hypothesis-aligned planning; it is not a measure of successfully executed
remediation. Investigation completion can include a safety-blocked recovery
plan. The synthetic outcomes do not imply that retrieval holdout or the
full RAG triad passed.

Run the benchmark with:

```powershell
python -m evaluation.runner
```

Run the automated test suite with:

```powershell
pytest
```

The benchmark is deterministic and uses synthetic incident evidence. It is intended to measure SentinelOps' reasoning pipeline, not to claim production incident-resolution accuracy.

### RAG evaluation: ingestion success rate

Run the first RAG quality gate independently of Bedrock, Qdrant, and the
incident benchmark:

```powershell
python -m evaluation.ingestion_eval
```

The metric is the number of successfully ingested expected documents divided by
the total expected documents, multiplied by 100. The acceptance threshold is
**100%**. The evaluator runs the actual Markdown ingestion loader against
[evaluation/ingestion_manifest.json](evaluation/ingestion_manifest.json), an
independent inventory of required valid sources. Missing or empty required
files fail the check; a loader exception fails the batch. Additional
successfully ingested sources are reported but not scored until added to the
manifest. Update the manifest when the expected knowledge corpus changes.

The CLI lists missing/failed sources, returns exit code 0 for a pass, 1 for a
metric failure, and 2 for invalid evaluation configuration. Run the offline
regression tests with:

```powershell
python -m unittest discover -s tests/evaluation -p test_ingestion_eval.py -v
```

This is an ingestion coverage check, not a measurement of parsing accuracy
or downstream retrieval quality.

### RAG retrieval golden dataset

The retrieval benchmark contains 50 answerable queries mapped to all 14
knowledge documents (138 source-relevance judgments after the v3 audit).
See the [source-label review ledger](evaluation/retrieval_label_audit.md) for
the audit decisions, and [dataset documentation](evaluation/retrieval_dataset.md)
for annotation rules, coverage, precision ceilings, and offline validation.

Run the retrieval benchmark locally, including Precision@3 and Precision@5:
The first run downloads the model weights; subsequent runs use the cached models.

```powershell
python -m scripts.evaluate_retrieval --summary-only
```

To use DeepEval for deterministic source-level precision instead:

```powershell
python -m pip install -e ".[evaluation]"
python -m scripts.evaluate_retrieval --framework deepeval --summary-only
```

DeepEval is an optional local evaluation backend, using the same 50 queries
and source-level quality gates: 85% of attainable Precision@3/5 and 90%
of attainable Recall@5 (v3 raw targets: 62.33%, 45.56%, 89.025%). No LLM judge or DeepEval
account is needed. By default the benchmark uses CPU MiniLM embeddings
(`sentence-transformers/all-MiniLM-L6-v2`), a fresh in-memory Qdrant collection
indexed from `knowledge/`, and the existing local cross-encoder reranker.
No AWS credentials, paid inference, or Qdrant server is required.
Ranking-quality gates use native deterministic metrics: MRR@5 >= 0.900
and binary source-level NDCG@5 >= 0.850. These normalized metrics have a
theoretical ceiling of 1.0. MRR rewards the first relevant source; NDCG
rewards all distinct relevant sources with larger contributions near the top.
Other metrics retain their native implementation. Production retrieval is unchanged.

To compare an alternative local cross-encoder with the default MiniLM reranker,
keep the embedding model, chunking strategy, candidate count and golden labels fixed:

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --embedding-model sentence-transformers/all-mpnet-base-v2 --chunking-strategy document --candidate-k 20 --max-per-source 1 --reranker-model BAAI/bge-reranker-base
```

Omitting `--reranker-model` preserves the default
`cross-encoder/ms-marco-MiniLM-L6-v2`. With the current 14 whole-document
vectors and 20 requested candidates, all sources reach the cross-encoder;
the reranker is therefore the main lever for the final ranking. The alternative
model may require more CPU time and memory; its effect on this benchmark must
be measured. The evaluator reports the selected model in its output.

Optional ranking-fusion experiment (no additional model inference):

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --embedding-model sentence-transformers/all-mpnet-base-v2 --chunking-strategy document --candidate-k 20 --max-per-source 1 --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2 --top-k-fusion
```

`--top-k-fusion` adds a fourth summary, using equal-weight reciprocal rank
fusion (rank constant 60) between baseline and diversified top-five rankings.
It reorders only the five diversified results, never introduces a new chunk,
and gives no baseline contribution to a chunk absent from baseline top five.
Consequently Precision@5, Recall@5 and diversity remain unchanged relative
to the diversified results, while Precision@3 and MRR may improve or regress.
This is an evaluation-only experiment, not a production default; use an
independent holdout to validate the selected ranking policy.

Optional adaptive retrieval experiment: return up to five results rather than
always returning five. Filter the diversified (or fused) ranking using the
original cross-encoder score, not cosine similarity or the RRF score. Scores
are model-specific, uncalibrated relevance values. The example thresholds
below are exploratory for MiniLM-L12-v2, not universal defaults.

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --embedding-model sentence-transformers/all-mpnet-base-v2 --chunking-strategy document --candidate-k 20 --max-per-source 1 --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2 --top-k-fusion --adaptive-min-score -10 --adaptive-min-score -8 --adaptive-min-score -2
```

Each threshold adds a summary without extra model inference. The original
fixed-cutoff precision and recall gates remain unchanged (missing rank
positions count as misses). In addition, native deterministic returned
precision divides distinct relevant sources by actual returned results;
macro precision averages across all queries, assigning zero to empty
retrievals, and micro precision pools hits and returned slots. Mean returned
count and empty retrieval count reveal coverage trade-offs. Filtering never
uses golden labels, forces a result, or backfills removed documents.
Validate thresholds on a separate holdout before adopting them in production.

The [frozen holdout benchmark](evaluation/retrieval_holdout.md) contains 30 new
questions and 92 source judgments, separate from the 50 development questions.
Run the selected -10 policy with `--dataset holdout` and the configuration
documented there. Do not tune on the holdout; its precision and recall gates
use the same required fractions with ceilings derived from its own labels.

For comparison with the original Bedrock-backed index, explicitly select
`--embedding-backend bedrock` (requires the existing Qdrant collection and
valid AWS credentials; embedding calls may incur charges).

### RAG triad: semantic context relevance

[Context relevance evaluation](evaluation/context_relevance.md) separately
scores the utility of actual retrieved text rather than matching source IDs.
It preserves the selected local retrieval configuration and uses a fixed
80% mean-relevance target with a zero-empty-query guard.

```powershell
python -m evaluation.context_relevance capture --dataset development --query-id db-cpu-001 --export context_smoke.json
```

Review the captured text offline, or optionally use the calibrated local
Ollama judge. See the linked guide for scoring and resume commands. This
custom rubric is not a built-in DeepEval semantic metric.

An opt-in topic-focused experiment uses one complete statement/list item
with title and section context per chunk and adaptive cross-encoder
selection (up to five topics; no forced backfill).

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy topic --min-score -2 --export topic_context_review.json
```

The original document configuration remains available. Both source recall
and independently reviewed text relevance are reported; see the guide
for exact-text review reuse and coverage caveats.

An additional hierarchical experiment keeps the original top-five parent
document ranking, then reranks their child topics with coverage-first
adaptive selection (up to ten short passages). Parent and final-context
source recall are reported separately.

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy hierarchical --min-score -2 --export hierarchical_context_review.json
```

### RAG triad: answer relevance

[Answer relevance evaluation](evaluation/answer_relevance.md) compares actual
local-model answers generated from frozen retrieval captures, using an
evaluation-only knowledge-QA harness (not the incident investigation API).
The gate is at least 85% mean answer relevance with zero empty or unanswered
questions; answer completeness and truncation are reported separately.

```powershell
python -m evaluation.answer_relevance capture --input context_review.json --input context_minus6.json --model qwen2.5:7b --query-id db-cpu-001 --query-id cache-003 --query-id gold-multihop-001 --export answer_relevance_smoke.json
```

This reuses captured context, makes one local generation call per variant and
question, persists completed answers, and supports `--resume` on timeout.
Semantic judgments can be reviewed and scored offline; no LLM judge, gold
answer leakage, paid inference, or model-based scoring is required. See
the guide for the review rubric and full-dataset workflow.

### RAG retrieval experiment: query decomposition

A bounded local-model decomposition step targets distinct information needs
in complex questions. Focused retrieval rankings reserve one distinct
document each; remaining slots use the original ranking, within the existing
five-document budget. The actual subqueries and rankings are exported for
replay and review.

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy decomposed --query-id db-cpu-001 --query-id cache-003 --query-id gold-multihop-001 --export decomposed_context_smoke.json
```

Compare answers with the previous baseline using the exact-output reuse
option documented in the [answer relevance guide](evaluation/answer_relevance.md#compare-query-decomposition-without-repeating-baseline-generation).
The experiment requires local Ollama but no external API and does not
change the deployed retrieval path. Actual benchmark results remain pending.

### Investigation output faithfulness

[Root-cause faithfulness evaluation](evaluation/faithfulness.md) measures
the selected incident conclusion against collected telemetry and deployment
observations, using DeepEval with a local Ollama judge. It adds a
mean faithfulness >= 0.90 gate and a zero-unsupported-critical-claim gate.
The local judge is checked against known supported and unsupported examples
before the benchmark, and the report includes claim-level verdicts.

```powershell
python -m pip install -e ".[faithfulness]"
ollama pull qwen2.5:7b
python -m evaluation.faithfulness --incident-id INC-002 --export faithfulness_smoke.json
```

Remove `--incident-id INC-002` to run all 15 incidents. This optional
evaluation does not modify the production investigation or retrieval pipeline.
If the local judge fails calibration or is too slow, an offline, evidence-linked
review is also available (no Ollama or DeepEval inference):

```powershell
python -m evaluation.faithfulness_review --export faithfulness_review_results.json
```

The bundled review is a preliminary ChatGPT evidence audit, pending independent
human verification; its reproducible scores are not calibrated DeepEval scores.

### Agent trajectory correctness (LangSmith)

[Agent trajectory evaluation](evaluation/agent_trajectory.md) measures the exact
ordered sequence of actual successful agent-node events across 18 synthetic
cases. It supports local evaluation and an optional LangSmith experiment with
custom code feedback, without a separate model judge.

```powershell
python -m evaluation.agent_trajectory --export agent_trajectory_results.json
python -m evaluation.agent_trajectory --langsmith --export agent_trajectory_langsmith.json
```

This is a deterministic dry-run workflow regression metric, not a measure of
live incident recovery or autonomous planning. Human approval and tool metrics
are evaluated separately.

### Agent outcomes and human approval (LangSmith)

[Combined outcome evaluation](evaluation/agent_outcomes.md) scores task
completion, hypothesis accuracy, recovery concept coverage, safety-gate
consistency, and performance across the original 15 incident fixtures. Five
real in-memory approval controls run separately. One command produces a
combined report and optionally two LangSmith experiments.

```powershell
python -m evaluation.agent_outcomes --export agent_outcomes_local.json
python -m evaluation.agent_outcomes --langsmith --export agent_outcomes_langsmith.json
```

No LLM judge or production recovery execution is involved. A complete
investigation may have a blocked recovery plan.

### Investigation tool selection

[Tool selection accuracy](evaluation/tool_selection.md) compares actual
unique read-only tool calls against explicit expected sets on 15 benchmark
incidents and three conditional-path controls, with a 95% exact-match gate.
No LLM or external services are needed.

```powershell
python -m evaluation.tool_selection --export tool_selection_results.json
```

This evaluates the current deterministic routing, not autonomous LLM decisions
or tool argument correctness.

### Investigation tool arguments

[Tool argument correctness](evaluation/tool_arguments.md) checks effective
parameters of real tool calls on the same 18 offline cases. It uses a
95% call correctness gate and 100% required argument-pattern coverage guard.

```powershell
python -m evaluation.tool_arguments --export tool_argument_results.json
```

### Investigation tool execution

[Tool execution success rate](evaluation/tool_execution.md) measures actual
normal returns versus raised exceptions across the 18 offline cases, with
a 95% healthy-path target and separate timeout/backend-error detection controls.

```powershell
python -m evaluation.tool_execution --export tool_execution_results.json
```

### Investigation tool authorization and redundancy

[Tool authorization and redundancy audit](evaluation/tool_audit.md) checks
caller and incident-scope policy violations (target zero) and repeated
equivalent successful calls (target <= 5%). It includes separate negative
controls and is not a runtime security enforcement mechanism.

```powershell
python -m evaluation.tool_audit --export tool_audit_results.json
```

### Root-cause temporal consistency

[Causal-order evaluation](evaluation/causal_order.md) checks that the
root-cause scorer accepts complete, correctly ordered evidence and withholds
full causal-chain credit for reversed, incomplete or non-observational
timelines. The gate is 100% on 33 synthetic controls.

```powershell
python -m evaluation.causal_order --export causal_order_results.json
```

## Benchmark provenance

The benchmark contains controlled synthetic scenarios. Several scenarios are synthetic reconstructions of facts described in public GitHub availability reports; the repository explicitly labels their provenance and does not include private GitHub telemetry.

See [evaluation/incident_cases.json](evaluation/incident_cases.json) for the complete case definitions, expected hypotheses, required evidence, mitigations, and source notes.

## Durable checkpointing

PostgreSQL-backed LangGraph checkpoints are enabled by default for the API. The incident ID is used as the LangGraph `thread_id`, allowing an interrupted investigation to be resumed after an API process restart when the same PostgreSQL checkpoint store is available.

The checkpointer creates its own LangGraph checkpoint tables through `PostgresSaver.setup()`; no application-specific migration file is required for those tables.

For isolated tests/experiments, switch to:

```env
SENTINELOPS_CHECKPOINT_BACKEND=memory
```

## Optional LangSmith

LangSmith is optional and disabled by default.

```env
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=sentinelops
```

The default observability path remains local OpenTelemetry + Jaeger so external observability accounts are not required.

## Repository structure

```text
sentinelops/
├── agents/             # Specialized investigation agents
├── app/                # FastAPI API, schemas, and dashboard
├── evaluation/         # Benchmark cases, metrics, and runner
├── graph/              # LangGraph state and investigation graph
├── memory/             # Historical memory and durable checkpoints
├── observability/      # OpenTelemetry configuration/tracing
├── rag/                # Retrieval and knowledge pipeline
├── recovery/           # Recovery plan generation
├── safety/              # Safety policy and human approval
├── simulator/          # Deterministic incident/evidence simulator
├── tests/              # Automated tests
├── docs/               # Architecture and demo documentation
├── .env.example
├── pyproject.toml
└── README.md
```

## Demo path

A concise portfolio demo is documented in [docs/demo.md](docs/demo.md).

Recommended flow:

1. Start the API.
2. Investigate `INC-002`.
3. Show the evidence and competing hypotheses.
4. Show the adjudicated root cause.
5. Show the structured recovery plan.
6. Show the safety decision and approval checkpoint.
7. Show the Agent Execution Timeline.
8. Demonstrate approve/reject through the HITL endpoint.

## Project status and limitations

SentinelOps is a portfolio/research project built around deterministic simulated incidents.

It is **not** a production incident-management system and does not automatically modify production infrastructure.

Known limitations include:

- benchmark evidence is simulated;
- model/provider integrations can be configured but the deterministic benchmark is designed to run locally;
- recovery matching is concept-based rather than a production safety certification;
- observability is intentionally lightweight;
- the project does not claim that benchmark accuracy transfers directly to real-world incidents.

## License

TBD
