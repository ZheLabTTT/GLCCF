import copy
import numpy as np
import networkx as nx

from config import TARGETS


def validate_task(task, count):
    source = task['source']
    if not isinstance(source, int) or not 0 <= source < count:
        raise ValueError('Invalid zero-based source ID')
    values = np.asarray([task['prediction'][k] for k in TARGETS], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Predicted physical demands must be finite and nonnegative')
    if not np.isfinite(task['arrival_time']):
        raise ValueError('A finite original arrival time is required')


def validate_state(state, count):
    if len(state['nodes']) != count or len(state['delays_s']) != count:
        raise ValueError('Every node must have a capacity/utilization row and source delay')
    for node in state['nodes']:
        for field in ('capacity_mips', 'capacity_mb'):
            if not 0 < node[field] < float('inf'):
                raise ValueError('Capacities must be positive and finite')
        for field in ('cpu_util', 'memory_util'):
            if not 0 <= node[field] <= 1:
                raise ValueError('Utilization must lie in [0, 1]')
        if not isinstance(node['active'], bool):
            raise ValueError('active must be Boolean')
    if any(d < 0 or np.isnan(d) for d in state['delays_s']):
        raise ValueError('Delays must be nonnegative; infinity marks unreachable nodes')
    observed = state.get('observed', [True] * count)
    if len(observed) != count or any(not isinstance(x, bool) for x in observed):
        raise ValueError('observed must be a Boolean vector')


def feasible_mask(graph, state, task, config):
    count = graph.number_of_nodes()
    validate_task(task, count)
    validate_state(state, count)
    reachable = nx.node_connected_component(graph, task['source'])
    prediction = task['prediction']
    observed = state.get('observed', [True] * count)
    if not observed[task['source']]:
        raise ValueError('The source observation must include its own node')
    return np.array([
        node['active'] and observed[i] and i in reachable and np.isfinite(state['delays_s'][i])
        and node['cpu_util'] + prediction['cpu_mips'] / node['capacity_mips'] <= config.cpu_threshold
        and node['memory_util'] + prediction['memory_mb'] / node['capacity_mb'] <= config.memory_threshold
        for i, node in enumerate(state['nodes'])
    ], dtype=bool)


def completion_time(state, task, node_id, now, config):
    wait = float(now) - task['arrival_time']
    if not np.isfinite(wait) or wait < 0:
        raise ValueError('Decision time cannot precede original arrival time')
    node = state['nodes'][node_id]
    projected = node['cpu_util'] + task['prediction']['cpu_mips'] / node['capacity_mips']
    residual = max(1.0 - projected + config.epsilon, config.epsilon)
    return wait + state['delays_s'][node_id] + task['prediction']['instruction_length_mi'] / (node['capacity_mips'] * residual ** config.kappa)


def effective_delay(delay, config):
    return float(delay) if delay <= config.sla_seconds else config.rho * config.sla_seconds


def reserve(state, task, node_id):
    node = state['nodes'][node_id]
    node['cpu_util'] += task['prediction']['cpu_mips'] / node['capacity_mips']
    node['memory_util'] += task['prediction']['memory_mb'] / node['capacity_mb']


def node_features(graph, state, task, config):
    mask = feasible_mask(graph, state, task, config)
    cap_cpu = max(n['capacity_mips'] for n in state['nodes'])
    cap_mem = max(n['capacity_mb'] for n in state['nodes'])
    features = []
    for i, node in enumerate(state['nodes']):
        pred = task['prediction']
        features.append([
            min(state['delays_s'][i] / config.delay_scale_seconds, 1.0),
            node['capacity_mips'] / cap_cpu,
            node['cpu_util'],
            node['memory_util'],
            node['capacity_mb'] / cap_mem,
            pred['cpu_mips'] / node['capacity_mips'],
            pred['memory_mb'] / node['capacity_mb'],
            pred['instruction_length_mi'] / (node['capacity_mips'] * config.sla_seconds),
            float(node['active']),
        ])
    features = np.asarray(features, dtype=np.float32)
    observed = np.asarray(state.get('observed', [True] * len(features)))
    features[~observed] = 0.0
    projected = np.array([n['cpu_util'] + task['prediction']['cpu_mips'] / n['capacity_mips'] for n in state['nodes']])
    return features, mask, np.minimum(projected / config.cpu_threshold, 1).astype(np.float32)


def copy_state(state):
    return copy.deepcopy(state)
