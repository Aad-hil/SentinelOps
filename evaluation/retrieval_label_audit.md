# Retrieval golden label audit (v3)

Audit date: 2026-12-12. Baseline: [v2 dataset at commit 8b68678](https://github.com/Aad-hil/SentinelOps/blob/8b68678a0a9bc20086299d08a57bf83a0ff29039/evaluation/retrieval_cases.json).

All 50 question texts and IDs were retained. The 14 original Markdown documents and their 40 indexed chunks were inspected for evidence. Labels were assessed at source-document level: direct answers and substantive evidence for a specific part of the question qualify; generic topical overlap alone does not. The review was performed without access to per-query retrieval rankings; it is an assistant-assisted editorial audit, not an independently human-validated ground truth. No metric targets or retrieval settings were changed.

Result: 8 label sets revised; 42 retained; 9 labels added, 2 removed; 131 → 138 positive labels.

| ID | Decision | Added / removed | Evidence or rationale |
|---|---|---|---|
| `db-cpu-001` | Retained | — | High CPU, query latency, topology and historical primary-saturation sources directly give primary-specific metrics and workload checks; other causes are conditional. |
| `db-deploy-001` | Retained | — | Validation/process describe change evidence; CPU, query and historical saturation sources show specific regression checks. |
| `app-errors-001` | Retained | — | Error-rate runbook, web model, request flow and database topology explain dependency failure and propagation to requests. |
| `rollback-001` | Retained | — | Rollback gives preconditions, and deployment process provides the metadata and causal evidence to capture; scenario is not explicitly database-specific. |
| `traffic-001` | Retained | — | Traffic checks compare request/query counts; CPU and query runbooks test workload changes and alternative traffic explanations. |
| `cache-001` | Retained | — | Cache runbook explicitly connects hit/eviction rates and increased backend requests to database load. |
| `query-001` | Retained | — | Query, CPU, historical and deployment-validation sources provide fingerprint, frequency, execution-time and workload measurements. |
| `network-001` | Revised | + `runbooks/database-high-cpu.md` | High CPU runbook, chunks 2–4: primary/replica comparison, load and resource metrics, and competing infrastructure explanations supply the database-side differential. |
| `db-cpu-002` | Revised | + `runbooks/database-query-latency.md` | Query Latency runbook, chunks 2–3: latency percentiles, execution count, rows examined and database time specify the query metrics to inspect. |
| `db-cpu-003` | Retained | — | Topology and request flow explain propagation; historical incident and error-rate runbook describe dependency degradation/application impact. |
| `db-query-002` | Retained | — | Query, CPU, topology and historical incident describe time, volume, resource pressure, and comparative checks. |
| `db-query-003` | Retained | — | Query runbook requires a causal relationship; CPU, historical pattern and validation supply workload-change evidence. |
| `deploy-002` | Retained | — | Validation and process describe post-release performance checks; error-rate runbook correlates application failures with deployment/dependency metrics. |
| `deploy-003` | Revised | + `runbooks/database-query-latency.md` | Query Latency runbook, chunks 3–4: compare against a healthy window, correlate the first abnormal query with deployment/configuration changes, and establish causation. |
| `rollback-002` | Revised | + `runbooks/database-high-cpu.md`; − `runbooks/application-error-rate.md` | High CPU runbook, chunk 5: explicitly recommends following rollback when impact is significant and a recent deployment is strongly correlated, after checking safety. Application Error Rate runbook only advises dependency investigation/escalation and does not establish rollback criteria. |
| `rollback-003` | Retained | — | Rollback verification explicitly requires service indicators to return toward baseline and failure signals to stop worsening. |
| `traffic-002` | Retained | — | Traffic runbook distinguishes stable volume/expensive queries; CPU and query runbooks provide alternative workload evidence. |
| `traffic-003` | Revised | + `architecture/request-flow.md`; + `runbooks/database-query-latency.md` | Request Flow, chunk 0: requests may call a relational database; Query Latency runbook, chunk 2: higher query execution frequency creates load even when individual requests appear normal. Together these explain the request-volume-to-database-pressure mechanism. |
| `cache-002` | Retained | — | Cache-specific hit/eviction/backend metrics and application error dependency checks directly support the outage investigation. |
| `cache-003` | Retained | — | Cache runbook explains loss of caching and consequent backend workload. |
| `network-002` | Retained | — | Network runbook provides transport metrics; request flow and error-rate runbook supply trace/dependency telemetry context. |
| `network-003` | Revised | + `runbooks/application-error-rate.md`; − `runbooks/database-query-latency.md` | Application Error Rate runbook, chunk 2: inspect endpoint latency, dependency traces and cache/network/deployment telemetry. Query Latency runbook assumes rising database query latency, which this question explicitly says does not explain the delay. |
| `errors-002` | Retained | — | Error-rate, flow and web sources connect dependency telemetry to failures; network adds specific transport error/retry evidence for a possible dependency path. |
| `errors-003` | Revised | + `architecture/github-web.md` | Web Application Service Model, chunk 0: explicitly calls for correlation of application-level errors with dependency telemetry and distributed traces. |
| `incident-002` | Retained | — | All six sources supply release, workload, primary-saturation and application-failure correlation evidence. |
| `architecture-001` | Retained | — | Request flow and web model describe shared dependencies; topology explains primary/replica workloads and saturation. |
| `gold-pool-001` | Retained | — | Connection pool incident explicitly lists utilization, acquisition time, wait queues and failures. |
| `gold-pool-002` | Retained | — | Pool incident explicitly compares pool metrics with database latency and config/application changes. |
| `gold-pool-003` | Retained | — | Pool incident warns expanding pool capacity without workload understanding can shift pressure to the database. |
| `gold-pool-004` | Revised | + `incidents/inc-002-summary.md` | Primary Database Saturation incident pattern, chunk 0: identifies primary CPU, query latency/volume, rows examined, locks/queue pressure and application errors as the alternative primary-saturation signals. |
| `gold-topology-001` | Retained | — | Database topology explicitly assigns writes to the primary and reads to replicas. |
| `gold-topology-002` | Retained | — | Database topology describes primary-only write path narrowing; high CPU runbook directs primary/replica comparison. |
| `gold-flow-001` | Retained | — | Topology, flow, web model, error-rate and primary saturation incident explain propagated latency/timeouts/errors. |
| `gold-flow-002` | Retained | — | Request flow identifies the largest dependency span; error-rate runbook directs inspection of dependency calls in traces. |
| `gold-deployment-001` | Retained | — | Deployment process explicitly lists version, timestamp and rollout status metadata. |
| `gold-deployment-002` | Retained | — | Deployment validation before-rollout section explicitly lists representative-environment checks. |
| `gold-deployment-003` | Retained | — | Release/process and validation sources identify change evidence; CPU/query and historical sources compare workload before/after. |
| `gold-rollback-001` | Retained | — | Rollback explicitly requires supported rollback, schema safety and policy approval checks. |
| `gold-rollback-002` | Retained | — | Rollback explicitly states baseline recovery and failure-signal verification. |
| `gold-cache-001` | Retained | — | Cache runbook explicitly says stable indicators make a cache explanation less likely. |
| `gold-cache-002` | Retained | — | Cache runbook explicitly identifies hit rate, evictions, backend request volume and errors. |
| `gold-network-001` | Retained | — | Network runbook explicitly lists connection errors, packet loss, retries and latency. |
| `gold-network-002` | Retained | — | Network runbook prioritizes database investigation; query and CPU runbooks specify workload checks. |
| `gold-traffic-001` | Retained | — | Traffic runbook explicitly lists baseline, endpoint distribution, execution rate, scaling and rate limiting. |
| `gold-traffic-002` | Retained | — | Traffic runbook says stable volume shifts focus to query behavior; CPU/query and validation describe expensive fingerprints and change comparisons. |
| `gold-errors-001` | Retained | — | Error-rate runbook directly states temporal precedence and unrelated endpoint/service patterns. |
| `gold-query-001` | Retained | — | Query Latency runbook explicitly lists plans, indexes, predicates and data-access changes. |
| `gold-query-002` | Retained | — | Query Latency, CPU and historical saturation sources list relevant fingerprint/execution/rows/load signals. |
| `gold-history-001` | Retained | — | Historical incident explicitly warns against treating it as proof and calls for current telemetry. |
| `gold-multihop-001` | Retained | — | All eight sources contribute release evidence, workload signals, dependency errors, traffic exclusion or rollback safety. |

## Limitations and next steps

- Some sources provide supporting rather than complete answers; borderline judgments should be reviewed by a domain expert. Source relevance is not proof that every chunk from that source is relevant.
- Re-run the same retrieval configuration against v3 and treat its result as a new baseline. Changes in scores caused by labels are not improvements in the retriever. Compare subsequent pipeline experiments only against the same fixed dataset.
- The current chunker emits six heading-only chunks (15% of 40). A title-aware merge of heading-only/short fragments and a document-first ranking experiment are promising next tests. All actual document texts are short (416–1,223 characters); assess model-token limits when using complete documents.
- Keep a separate held-out dataset once tuning begins, and label chunk-level relevance independently if evaluating the quality of retrieved evidence.
