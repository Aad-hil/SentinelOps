# RAG triad — answer relevance

**Question:** Does the generated answer directly address the user's question,
without unrelated or generic statements?

SentinelOps' production API returns structured incident investigations. The
50 retrieval questions are a separate knowledge-QA benchmark, not production
incident requests. This evaluation-only harness generates actual local-model
answers using the exact saved retrieval contexts. It does not replace the
incident graph, execute recovery actions, change retrieval defaults, or
pretend that a generated QA answer is an investigation result.

## Metric and acceptance

Split the verbatim answer into deterministic sentence/list-item units, keeping
heading context for interpretation (not standalone facts). A heading-only
answer remains reviewable. Assess each unit against the original question:

- **1** — directly answers a requested part, or supplies a materially helpful
  explanation, mechanism or diagnostic check.
- **0** — off-topic detail, generic advice, repetition without new utility,
  vague restatement, unsupported non-answer, or merely keyword overlap.

Per query, answer relevance = relevant units / all answer units (zero for
empty answers). Macro-average over all questions, including failures. The
project gate is **mean relevance >= 85%, zero empty answers, and zero
unanswered questions**. The reviewer must also assess the answer's coverage:
complete (1), partial (0.5), or none (0). Average coverage and complete-answer
count are separate diagnostics: a concise but incomplete answer can have
high relevance, so do not choose configurations on relevance alone.
Truncated answers are explicitly counted. Correctness and grounding against
retrieved evidence are separate metrics; an on-topic false claim can be
relevant but unfaithful.

This is a custom semantic review rubric, not a deterministic proxy for
semantic judgment or the built-in DeepEval AnswerRelevancyMetric. Scores
inherit the reviewer identity and limitations; a selected-query smoke test
cannot establish a full-dataset pass.

## 1. Capture paired answers

Use the existing full-document context capture and the hierarchical -6
capture. The latter had the strongest final source recall among tested
hierarchical thresholds (85.27%), while full documents reached 90.30%.
Neither passed both context relevance and source recall gates, so this
comparison does not promote either experimental configuration to production.

Start Ollama and use an installed local model. The example uses the existing
qwen2.5:7b model. Do not change the model weights/tag, prompt, temperature,
token limits, corpus or queries between variants or resume attempts.

```powershell
python -m evaluation.answer_relevance capture --input context_review.json --input context_minus6.json --model qwen2.5:7b --query-id db-cpu-001 --query-id cache-003 --query-id gold-multihop-001 --export answer_relevance_smoke.json
```

If these files are missing, recreate the original captures first:

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy document --export context_review.json
python -m evaluation.context_relevance capture --dataset development --strategy hierarchical --min-score -6 --export context_minus6.json
```

The harness validates captured text, query IDs, dataset, hashes and exact
parent ranking/contents before generation; it rejects mismatched variants.
Only the actual selected contexts and query enter the generation prompt.
Gold labels, prior relevance judgments, parent-only context in the child
variant and expected answers are never sent to the generator. Generation
uses one local Ollama chat request per variant/query, with a fixed prompt,
temperature 0, seed 42, 8192 context tokens and 256 maximum output tokens.
No remote API, embedding rerun, vector DB, DeepEval judge or extra package
installation is required for generation from saved captures. A timeout or
connection failure leaves completed answers intact; repeat the same command
with `--resume` and optionally increase `--timeout` (default 600 seconds).
Existing capture files are not overwritten.

The smoke test uses three deliberately selected questions (six calls), not
a representative validation sample. After validating the workflow, remove
all `--query-id` options and use a new export path (100 local calls for
50 paired development queries). Keep the 30-query holdout evaluation
separate using holdout context captures; freeze configurations before it.

### Compare query decomposition without repeating baseline generation

Capture the same three questions with the decomposed strategy described in
[context relevance](context_relevance.md#query-decomposition-experiment).
Use the previous answer smoke export as an answer reference:

```powershell
python -m evaluation.answer_relevance capture --input context_review.json --input decomposed_context_smoke.json --reference answer_relevance_smoke.json --model qwen2.5:7b --query-id db-cpu-001 --query-id cache-003 --query-id gold-multihop-001 --export answer_decomposition_smoke.json
```

The exact original-query ranked documents in the decomposition trace must
match the document baseline. Reference answers are reused only when the
dataset, generation configuration, retrieval configuration, question ID and
context hash match. The existing verbatim output and finish reason are
retained, with provenance and cleared semantic labels. Three matching
baseline outputs mean only three new answer-generation calls. A mismatched
reference is rejected rather than silently used. If the original answer
export is unavailable, omit `--reference` to regenerate both variants.
Resume interrupted capture with `--resume`, as before. This remains an
evaluation-only experiment, and it does not assert that decomposition wins.

## 2. Review and score offline

In the generated JSON, each `variants[].answers[].result` contains the
verbatim answer, derived units, finish reason and content hash. Keep those
fields unchanged. For each answer, supply:

- `labels`: an ordered array of 0/1 integers, exactly one per unit.
- `coverage`: `"complete"`, `"partial"`, or `"none"` according to whether
  the answer addresses every requested part, some parts, or none.
- `review_reason`: a brief query-specific explanation of the judgment.

A refusal that provides no substantive answer to an answerable question
has coverage "none". Do not invent labels for ungenerated answers; an
empty generated answer uses `[]` with coverage "none". Assess relevance
against the question independently of the retrieval strategy and, where
possible, blind the reviewer to the variant identity. Do not award a
higher relevance score merely for retrieving a gold source or because
the generator repeated a source phrase.

```powershell
python -m evaluation.answer_relevance score --input answer_relevance_smoke_reviewed.json --reviewer "Human reviewer" --export answer_relevance_smoke_results.json
```

Use the actual reviewer identity (e.g. "ChatGPT assistant review; independent
human verification pending" for assistant labels). No semantic aggregate
is produced when answers or reviews are incomplete, malformed or stale.
The scorer exits 0 if all tested variants meet the relevance gate, 1 on a
valid gate failure, 2 on incomplete/invalid input.

Compare macro relevance, coverage, unanswered/truncated counts, context
relevance and source recall jointly. Assess faithfulness of these actual QA
answers separately before selecting a deployment configuration. The previous
incident-root-cause faithfulness review is not a QA-grounding measurement.
