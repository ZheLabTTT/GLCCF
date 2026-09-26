# GLCCF modules and implementation

| Manuscript definition | Implementation |
| --- | --- |
| CPU, memory, instruction-length predictions | config.TARGETS; DemandHead has three Softplus branches |
| Submission metadata only, causal 32-task window | TraceSequenceDataset and DemandPredictor |
| Dimension-scaled prediction MSE | train_predictor: sum of squared errors weighted by inverse training RMS squared |
| Active/reachable and projected CPU/memory feasibility | physical.feasible_mask, used by expert and student |
| Arrival-based delay and congestion exponent | physical.completion_time, AdmissionQueue |
| SLA penalty rho * deadline | physical.effective_delay |
| Projected-utilization standard deviation objective | hho_labeler.rollout |
| Fixed training-only normalized objective bounds | fit_bounds; clipping at [0,1]; serialized and reused |
| Load-adaptive coefficients 15 and 10 | config.Config; weights use pre-assignment average utilization |
| Cluster-wide exponential danger plus ban penalty | hho_labeler.danger sums every node |
| Offline suffix only | suffix bounded by trajectory/partition; student data excludes suffix/global state |
| Feasible graph-walk candidates | search initializes feasible nodes; graph_walk rejects an infeasible endpoint by retaining the nearest feasible prefix position |
| Normalized source hops, delay, squared projected load | TopologyAwarePolicy physical bias |
| Positive trainable attention temperature | Softplus parameterization |
| Feasibility before attention/probability normalization | masked attention keys and masked policy logits; empty sets never enter softmax |
| Hard expert supervision | masked hard-label cross-entropy |
| Per-source recent-assignment memory | separate rows; +1 then decay .60, penalty weight 3 |
| Every 5,000 feedback records, warm start, validate then deploy | FeedbackCoordinator with explicit external stage callbacks |

## Implementation details

The core modules use the following settings and procedures:

- The reference TCN uses three 32-channel residual blocks, kernel 2, dropout .2; TATP uses hidden size 64, two attention heads, two layers. Predictor Adam uses .001; policy AdamW uses .0005 and weight decay .0001. Epoch counts and seeds are configurable CLI arguments.
- Predictor dimension scales use training-target RMS. Predictions are expressed in physical units, and the training-target scales determine the loss weights.
- Offline rollout greedily minimizes projected CPU utilization among feasible targets; CPU and memory reservations persist through the short K-step rollout. The current task plus rolled-out tasks contribute their mean effective delay. Future tasks with an empty feasible set receive the SLA penalty.
- The graph walk uses weighted shortest paths. If its proposed endpoint is resource-infeasible, it walks back along that prefix to a feasible node.
- The source-conditioned encoder uses the named nine-channel representation documented in data/README.md.
- Future metadata is privileged only for offline teacher look-ahead. Student validation labels are generated from a held-out offline validation partition.
- SLA duration, delay normalization scale, and trace reference capacities are explicitly configurable. The examples demonstrate a three-node setup.

## Runtime interfaces

The runtime consumes source-local state snapshots and predicted task demands. The admission queue tracks original arrival times, waiting durations and pre-dispatch expiry. The caller supplies updated physical states and task-completion events, while the queue returns dispatch decisions and projected resource reservations.

FeedbackCoordinator provides thread-safe feedback collection and a serial update interface. An external worker calls update_if_ready after the record threshold is reached. Stage callbacks write candidate checkpoints, refresh causal predictions, regenerate expert labels, fine-tune the policy and validate the candidate. Successful validation updates the deployment references for the caller to load.

## Automated tests

The test suite covers target conversion, causal convolutions and padding, physical feasibility, objective normalization, graph-based labels, policy masking, per-source assignment memory, admission expiry, feedback thresholds, and synthetic training/inference execution.
