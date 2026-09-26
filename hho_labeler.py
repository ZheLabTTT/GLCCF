import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np

from config import Config, FORMAT
from physical import completion_time, copy_state, effective_delay, feasible_mask, reserve
from topology import load_topology


def read_records(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    previous = {}
    seen_ids = set()
    for record in records:
        if record['partition'] not in ('train', 'validation'):
            raise ValueError('Expert generation accepts offline train/validation archives only, never test trajectories')
        key = (record['trajectory_id'], record['partition'])
        now = float(record['time'])
        if not np.isfinite(now) or now < previous.get(key, -np.inf):
            raise ValueError('Offline records must be chronological within each trajectory')
        previous[key] = now
        uid = (record['trajectory_id'], record['task']['id'])
        if uid in seen_ids:
            raise ValueError('Duplicate task IDs within a trajectory')
        seen_ids.add(uid)
    if not records:
        raise ValueError('No offline records')
    return records


def suffix(records, index, k):
    current = records[index]
    result = []
    for following in records[index + 1:]:
        if (following['trajectory_id'], following['partition']) != (current['trajectory_id'], current['partition']):
            break
        if len(result) == k:
            break
        result.append(following)
    return result


def rollout(graph, record, candidate, future, config):
    state = copy_state(record['global_state'])
    if not feasible_mask(graph, state, record['task'], config)[candidate]:
        raise ValueError('An expert candidate must belong to the feasible set')
    delay = completion_time(state, record['task'], candidate, record['time'], config)
    costs = [effective_delay(delay, config)]
    reserve(state, record['task'], candidate)
    for row in future:
        state['delays_s'] = list(row['global_state']['delays_s'])
        task = row['task']
        feasible = np.flatnonzero(feasible_mask(graph, state, task, config))
        if not len(feasible):
            costs.append(config.rho * config.sla_seconds)
            continue
        target = min(feasible, key=lambda n: state['nodes'][n]['cpu_util'] + task['prediction']['cpu_mips'] / state['nodes'][n]['capacity_mips'])
        delay = completion_time(state, task, target, row['time'], config)
        costs.append(effective_delay(delay, config))
        reserve(state, task, target)
    utilization = np.array([n['cpu_util'] for n in state['nodes']])
    return np.array([np.mean(costs), np.std(utilization)]), utilization


def danger(utilization, config):
    excess = np.maximum(np.asarray(utilization) - config.warning_threshold, 0)
    return float(np.expm1(config.eta * excess).sum() + config.ban_penalty * (np.asarray(utilization) > config.cpu_threshold).sum())


def fitness(raw, projected, original_state, bounds, config):
    low, high = np.asarray(bounds['minimum']), np.asarray(bounds['maximum'])
    normalized = np.clip((raw - low) / (high - low + config.epsilon), 0, 1)
    mean_util = np.mean([n['cpu_util'] for n in original_state['nodes']])
    alpha = 1 + config.alpha * mean_util ** 2
    beta = 1 + config.beta * (1 - mean_util) ** 2
    return float(np.dot([alpha, beta], normalized) + danger(projected, config))


def fit_bounds(graph, records, config):
    values = []
    for index, row in enumerate(records):
        if row['partition'] != 'train':
            continue
        if row['time'] - row['task']['arrival_time'] >= config.sla_seconds:
            continue
        for target in np.flatnonzero(feasible_mask(graph, row['global_state'], row['task'], config)):
            raw, _ = rollout(graph, row, target, suffix(records, index, config.look_ahead_k), config)
            values.append(raw)
    if not values:
        raise ValueError('No feasible training candidates for objective normalization')
    values = np.asarray(values)
    return {'format': FORMAT, 'minimum': values.min(0).tolist(), 'maximum': values.max(0).tolist(),
            'source_partition': 'train', 'config': config.to_dict()}


def graph_walk(graph, source, target, ratio, feasible):
    path = nx.shortest_path(graph, source, target, weight='weight')
    index = int(np.clip(ratio, 0, 1) * (len(path) - 1))
    for position in range(index, -1, -1):
        if feasible[path[position]]:
            return path[position]
    return source


def search(graph, row, future, bounds, config, seed):
    if row['time'] - row['task']['arrival_time'] >= config.sla_seconds:
        return None, {}
    mask = feasible_mask(graph, row['global_state'], row['task'], config)
    choices = np.flatnonzero(mask)
    if not len(choices):
        return None, {}
    rng = np.random.default_rng(seed)
    population = rng.choice(choices, size=config.num_hawks)
    visited = {}

    def score(node):
        node = int(node)
        if node not in visited:
            raw, projected = rollout(graph, row, node, future, config)
            visited[node] = fitness(raw, projected, row['global_state'], bounds, config)
        return visited[node]

    rabbit = min(population, key=score)
    for iteration in range(1, config.max_iter + 1):
        for i, position in enumerate(population):
            energy = 2 * rng.uniform(-1, 1) * (1 - iteration / config.max_iter)
            peer = rng.choice(population) if abs(energy) >= 1 else rabbit
            ratio = rng.random() if abs(energy) >= 1 else 1 - abs(energy)
            if nx.has_path(graph, int(position), int(peer)):
                population[i] = graph_walk(graph, int(position), int(peer), ratio, mask)
            if score(population[i]) < score(rabbit):
                rabbit = population[i]
    return int(rabbit), visited


def label_records(graph, records, bounds, config, seed=42):
    if bounds.get('format') != FORMAT or bounds.get('source_partition') != 'train':
        raise ValueError('Training-calibrated bounds are required')
    if bounds.get('config') != config.to_dict():
        raise ValueError('Bounds configuration differs from the labeling configuration')
    low, high = np.asarray(bounds['minimum']), np.asarray(bounds['maximum'])
    if low.shape != (2,) or high.shape != (2,) or not np.isfinite([low, high]).all() or (high < low).any():
        raise ValueError('Invalid fixed objective normalization bounds')
    result = []
    for index, row in enumerate(records):
        action, evaluated = search(graph, row, suffix(records, index, config.look_ahead_k), bounds, config, seed + index)
        if action is None:
            continue
        local_mask = feasible_mask(graph, row['local_state'], row['task'], config)
        global_mask = feasible_mask(graph, row['global_state'], row['task'], config)
        if not np.array_equal(local_mask, global_mask):
            raise ValueError('Teacher/student feasible sets disagree; provide the same authoritative action boundary')
        item = {k: row[k] for k in ('trajectory_id', 'partition', 'time', 'task', 'local_state')}
        item['expert_action'] = action
        item['evaluated_fitness'] = evaluated
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--topology', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--bounds', required=True)
    parser.add_argument('--fit-bounds', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    graph, config, records = load_topology(args.topology), Config.load(args.config), read_records(args.input)
    bounds_path = Path(args.bounds)
    if args.fit_bounds:
        if bounds_path.exists():
            raise ValueError('Refusing to recalibrate an existing bounds file')
        bounds = fit_bounds(graph, records, config)
        bounds_path.parent.mkdir(parents=True, exist_ok=True)
        bounds_path.write_text(json.dumps(bounds, indent=2), encoding='utf-8')
    else:
        bounds = json.loads(bounds_path.read_text(encoding='utf-8'))
    rows = label_records(graph, records, bounds, config, args.seed)
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError('Do not overwrite the input archive')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    print(json.dumps({'input_records': len(records), 'labeled_records': len(rows), 'deferred_records': len(records) - len(rows)}))


if __name__ == '__main__':
    main()
