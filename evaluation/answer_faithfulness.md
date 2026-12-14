# RAG triad: final evaluation protocol

The experiments compare a frozen knowledge QA harness, not the production
incident graph. The existing document strategy (MPNet, MiniLM-L12, 20
candidates, five distinct documents, constrained RRF) remains the default.

## Freeze and validate selective decomposition

The new selective strategy skips the model for questions without a secondary
explicit question/action; otherwise the local model is asked to split only
independently requested tasks. It keeps the same five-document budget.
The syntax gate is conservative, English-oriented and may miss implicit
multi-hop questions or admit some simple ones. The model may still produce
imperfect subqueries. The route never reads golden labels or retrieved text.
Legacy captures and strategies remain valid.

Do not tune against holdout labels. Capture both configurations on the
same untouched-in-this-experiment holdout dataset with the frozen settings.
The holdout had been used for earlier experiments, so it is not a pristine
independent final test set. Use a new set before claiming external generalization.

```powershell
python -m evaluation.context_relevance capture --dataset holdout --strategy document --export holdout_document_context.json
python -m evaluation.context_relevance capture --dataset holdout --strategy selective --export holdout_selective_context.json
```

Each command reports source Recall@5; the recall gate is still 90% of the
dataset-specific attainable ceiling. Context relevance requires reviewing all
unique text units against each question. Do not treat source recall as semantic
context relevance. The context relevance target remains 80%.

```powershell
python -m evaluation.answer_relevance capture --input holdout_document_context.json --input holdout_selective_context.json --model qwen2.5:7b --reuse-identical-prompts --export holdout_answers.json
```

The optional flag reuses actual generated output only if the full ordered
model request (question, selected source text, generation configuration) is
identical. Reused answer provenance is recorded; trace-specific hashes are
recomputed. This reduces CPU inference and isolates retrieval differences,
rather than estimating generation variability. Use the same command with
`--resume` after an interruption. Review answer relevance separately using the
existing rubric (85% target).

## Faithfulness: evidence-backed offline review

Unlike answer relevance, this asks whether every substantive answer unit is
supported by the actual retrieved text. Do not use golden answers, external
knowledge, source names alone, or the incident's expected diagnosis. Load the
captured answer file (raw or reviewed); prepare the review template:

```powershell
python -m evaluation.answer_faithfulness prepare --input holdout_answers.json --export holdout_faithfulness_review.json
```

The artifact contains the exact context text and answer units, with one
review entry per unit. Review each unit (including its heading and question).
Fill `verdict`, `reason`, and `evidence` for each unit. A supported unit
must have every assertion and recommendation grounded at its stated strength.
If a unit contains multiple assertions, one unsupported assertion makes the
whole unit unsupported or borderline. This is conservative **unit-based** scoring,
not an atomic claim count.

- `supported`: all substantive content follows from retrieved evidence.
- `unsupported`: at least one material assertion is not supported.
- `borderline`: the evidence is ambiguous or does not justify causal strength.
- `contradicted`: the retrieved evidence conflicts with a substantive assertion.
- `abstention`: a genuine statement of insufficient information without new
  substantive claims. Explain why it is warranted; an unjustified abstention
  should not be labeled as justified.

Evidence entries are objects containing the actual context rank and a verbatim
quote from that context. Supported and contradicted verdicts require at least
one quote, and multiple quotes may be required to support a compound unit.
Other verdicts may include quotes explaining their rationale. The scorer checks
quote presence, answer fingerprints and complete ordered reviews; it cannot
automatically establish semantic entailment or the honesty of reviewer labels.

```json
{"unit_id": 1, "verdict": "supported", "reason": "The runbook explicitly recommends this check.", "evidence": [{"rank": 1, "quote": "exact text from the captured context"}]}
```

After completing the judgments, score offline with the actual reviewer's name:

```powershell
python -m evaluation.answer_faithfulness score --input holdout_faithfulness_review.json --reviewer "Reviewer name and method" --export holdout_faithfulness_scored.json
```

The gate is mean per-answer unit support >= 90%, zero unsupported,
borderline or contradicted units, zero unscorable or truncated answers.
Justified abstentions are excluded from the substantive-unit denominator;
answers with no substantive units cannot satisfy this answerable-question
benchmark. Both macro and micro support are reported. A selected-query
pass is never a full-dataset pass. This is offline semantic review,
not a calibrated DeepEval judge score. Report reviewer identity and validation
status separately. Faithfulness does not establish factual correctness outside
the context; answer relevance and context relevance remain separate.

## Decision

Keep the existing default unless a frozen candidate demonstrates better
answer quality without losing source recall or faithfulness. If the context
relevance target fails, record the failure (even if answers improve); never
lower a threshold to manufacture a passing triad.
