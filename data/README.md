# Data contracts: paper-v2

No real datasets, production topology, or pretrained weights are included.

## Predictor CSV

Required columns:

`submit_time,user_id,priority,scheduling_class,submit_hour,cpu_mips,memory_mb,instruction_length_mi`

- Rows are chronological by submit_time; all physical labels are finite and nonnegative.
- priority is an integer in 0..11; scheduling_class in 0..3; submit_hour is raw hour in [0,24), divided by 24 exactly once inside the code.
- user_id is a string. A train-only dictionary maps unseen users to reserved ID 0.
- CPU is MIPS, memory MB, and instruction length MI. These are post-execution supervision labels and are never input features.
- Full data is split chronologically 70/10/20. Each endpoint receives its causal 32-record metadata window. Earlier-partition metadata may appear in later windows, but future metadata and realized labels cannot.
- Lambda uses inverse squared training RMS target scales, saved with the checkpoint. It remains fixed in validation/test and warm starts.

## Optional legacy conversion

prepare_targets.py requires real_duration (seconds), real_cpu_mean and real_mem_mean plus three explicit reference capacities. CPU and memory fractions are converted to MIPS and MB using supplied reference capacities. Instruction length follows the inspected simulator workload rule:

`MI = max(10, floor(min(duration_seconds, 600) * length_reference_mips * max(cpu_fraction, 0.001)))`

This conversion is performed once on offline labels. It is not run on predicted duration at inference, and does not imply that trace data contains measured instruction counts. Verify units and reference capacities before use; no automatic guessing of fractions versus physical quantities occurs.

## Topology XML

Use `<links>` containing `<link left="0" right="1" delay="0.01" />`. IDs are zero-based and contiguous. Declare isolated nodes as `<node id="2" />`. Delay is a nonnegative link weight in seconds. Disconnected components are supported; unreachable targets are excluded. Runtime `delays_s` contains source-to-destination end-to-end delays, not merely XML link weights.

## Scheduling JSONL

Each line is an object with:

- trajectory_id: offline episode ID.
- partition: train or validation; test is rejected by the expert-labeling CLI.
- time: decision time in seconds.
- task: id, source, arrival_time, prediction.
- prediction: named cpu_mips, memory_mb, instruction_length_mi values supplied by the trained predictor.
- global_state: the centralized offline teacher snapshot.
- local_state: only the source-available cached observation. Do not populate it from a privileged global snapshot unless such information was genuinely locally available.
- metadata: required only when predict_records.py is used; submit_time, user_id, priority, scheduling_class, submit_hour.

Each state contains a nodes list indexed by node ID and delays_s with the same length. A node has capacity_mips, capacity_mb, cpu_util, memory_util, active. Utilizations lie in [0,1], capacities are positive, active is Boolean. local_state additionally requires an observed Boolean vector, including the source. Unobserved node features are zeroed and those nodes cannot be selected.

Teacher and student feasible masks must agree. If local observation cannot establish the same feasible set, labeling fails with an explicit error instead of inventing observations. Separate offline trajectories/partitions must not be interleaved; look-ahead stops at their boundary. Metadata supplied to predict_records.py must follow the cluster-wide submission order.

Labeled JSONL retains task, time and local_state, and adds expert_action plus evaluated_fitness for diagnostics. The learner does not consume global_state, future tasks, or evaluated_fitness.

## Online request

A request requires only task, time and local_state, in the same physical units. See examples/request.json for a synthetic three-node request. No realized target, expert future, or global state is needed. Admission retries must retain arrival_time; time advances. The queue returns waiting for an empty feasible set and expired when admission waiting reaches the SLA.

## Physical feature encoding

The shared encoder produces nine per-node channels:

1. clipped source-delay / configured delay scale;
2. CPU capacity / maximum capacity in the supplied observation;
3. current CPU utilization;
4. current memory utilization;
5. memory capacity / maximum memory capacity in the supplied observation;
6. predicted CPU / node CPU capacity;
7. predicted memory / node memory capacity;
8. predicted MI / (node CPU capacity * SLA seconds);
9. active indicator.

Projected utilization and source-to-node normalized hop distances are supplied separately to attention. No old divide-by-1000 normalization is applied.
