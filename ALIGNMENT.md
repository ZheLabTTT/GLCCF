# Manuscript alignment and explicit implementation choices

| Manuscript definition | v2 implementation |
| --- | --- |
| CPU, memory, instruction-length predictions | config.TARGETS; DemandHead has three Softplus branches |
| Submission metadata only, causal 32-task window | TraceSequenceDataset and DemandPredictor |
| Dimension-scaled prediction MSE | train_predictor: sum of squared errors weighted by inverse training RMS squared |
| Active/reachable and projected CPU/memory feasibility | physical.feasible_mask, used by expert and student |
| Arrival-based delay and congestion exponent | physical.completion_time, AdmissionQueue |
| SLA penalty rho * deadline | physical.effective_delay |
| Projected-utilization standard deviation objective | hho_labeler.rollout (not variance times an arbitrary coefficient) |
| Fixed training-only normalized objective bounds | fit_bounds; clipping at [0,1]; serialized and reused |
| Load-adaptive coefficients 15 and 10 | config.Config; weights use pre-assignment average utilization |
| Cluster-wide exponential danger plus ban penalty | hho_labeler.danger sums every node |
| Offline suffix only | suffix bounded by trajectory/partition; student data excludes suffix/global state |
| Feasible graph-walk candidates | search initializes feasible nodes; graph_walk rejects an infeasible endpoint by retaining the nearest feasible prefix position |
| Normalized source hops, delay, squared projected load | TopologyAwarePolicy physical bias |
| Positive trainable attention temperature | Softplus parameterization |
| Feasibility before attention/probability normalization | masked attention keys and masked policy logits; empty sets never enter softmax |
| Hard expert supervision | cross-entropy only; no Focal Loss or KL soft fitness targets |
| Per-source recent-assignment memory | separate rows; +1 then decay .60, penalty weight 3 |
| Every 5,000 feedback records, warm start, validate then deploy | FeedbackCoordinator with explicit external stage callbacks |

## Choices not uniquely specified in the manuscript

The release makes these choices explicit rather than claiming they were recovered from historical experiments:

- The reference TCN retains three 32-channel residual blocks, kernel 2, dropout .2; TATP uses hidden size 64, two attention heads, two layers. Predictor Adam uses .001; policy AdamW uses .0005 and weight decay .0001. Epoch counts and seeds are CLI arguments, not claims about a historical training run.
- Predictor dimension scales use training-target RMS. Inference remains in physical units; the scales weight the loss, not the output units.
- Offline rollout greedily minimizes projected CPU utilization among feasible targets; CPU and memory reservations persist through the short K-step rollout. The current task plus rolled-out tasks contribute their mean effective delay. Future tasks without a feasible node incur the SLA penalty; no completion-event release model is invented.
- The graph walk uses weighted shortest paths. If its proposed endpoint is resource-infeasible, it walks back along that prefix to a feasible node. The paper does not specify this repair tie-break.
- The source-conditioned encoder uses the named nine-channel representation documented in data/README.md. This is not a reinterpretation of undocumented legacy matrix columns.
- Future metadata is privileged only for offline teacher look-ahead. Student validation labels may be generated from a held-out offline validation partition; test/evaluation trajectories are rejected.
- SLA duration, delay normalization scale, and trace reference capacities are mandatory external choices. Values in examples are illustrative, not paper measurements.

## Boundaries that Python alone cannot establish

This implementation does not replace a physical simulator. Network/VM execution, state-observation transport, completed-task outcome measurement and post-execution resource release must be supplied externally. The admission queue accounts for waiting and pre-dispatch expiry, but does not claim simulator end-to-end deadline enforcement.

FeedbackCoordinator is a thread-safe coordination interface, not a background training service. Callbacks must use separate output checkpoints, causal refreshed predictions, training-only objective calibration, held-out validation and a real deployment loader. A pointer update inside Python is not evidence of Java-side hot deployment.

No claims are made that pre-existing logs, trained weights, or paper figures were produced by this newly aligned code. Old checkpoints are incompatible and new experimental results require retraining and re-evaluation.
