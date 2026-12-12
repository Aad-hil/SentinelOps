# Root-cause temporal consistency

**Metric:** percentage of controlled cases in which causal-chain completeness
matches the manually defined timeline expectation.

```
temporal consistency = correctly classified timelines / all evaluated timelines
```

The pass gate is **100%**, because a backwards timeline must never receive
full chronological credit. This is a deterministic invariant, not a
statistical accuracy threshold or a calibrated confidence score.

## Controlled cases

The evaluator calls the real root-cause hypothesis generator using 33
synthetic evidence sets spanning H1 (deployment), H2 (traffic) and H5
(query regression). Each family contains all six permutations of three
distinct event times, one shuffled-arrival positive, and four negative
controls: missing mechanism, unknown trigger time, retrieved knowledge
instead of observed trigger, and recovery instead of trigger.

The expectation comes from the constructed event order and event type, not
from the ranker's output. No LLM, external backend or live retrieval is needed.

## Results

| Metric | Before | After |
| --- | ---: | ---: |
| Valid timelines accepted | 6/6 | 6/6 |
| Invalid/incomplete timelines denied full credit | 6/27 | 27/27 |
| Temporal consistency | 36.36% | 100.00% |
| Gate | FAIL | PASS |

Previously the root-cause score divided the number of stages containing
keyword matches by three, even if those matches could not be placed in
chronological order. Now it divides the number of ordered, timestamped
stages actually selected by three. Untimed evidence and knowledge-context
items cannot establish chronology. Recovery remains excluded from trigger
and mechanism matching. Context and untimed observations can still inform
other ranking signals.

The existing 15-incident development benchmark retains 100% Top-1 accuracy
and Top-3 recall after this correction.

## Run

```powershell
python -m evaluation.causal_order --export causal_order_results.json
```

Exit codes: 0 = all controls pass; 1 = metric gate fails; 2 = evaluation
incomplete. The exported JSON records each target hypothesis, expected
completeness, actual causal score, selected synthetic source identifiers
and verdict.

## Limitations

This checks chronological compatibility of the scorer's role matches, not
causal proof, semantic relevance of every matched observation, critic or
adjudication decisions, or calibrated final confidence. Equal timestamps
are allowed for simultaneous observations, and a record may match multiple
roles. A partial causal score does not necessarily suppress the entire
hypothesis. The controls cover only three hypothesis families; the existing
incident regression benchmark is not an independent holdout.
