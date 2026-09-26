import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import Config, FORMAT
from model import TopologyAwarePolicy
from physical import node_features
from topology import load_topology


def normalized_hops(graph, source):
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    diameter = max((d for values in distances.values() for d in values.values()), default=1)
    return np.asarray([distances[source].get(n, max(diameter, 1)) / max(diameter, 1) for n in range(len(graph))], dtype=np.float32)


def encode_observation(graph, row, config):
    state = row['local_state']
    if 'observed' not in state:
        raise ValueError('Explicit local observation visibility is required')
    features, mask, projected = node_features(graph, state, row['task'], config)
    return (torch.tensor(features), torch.tensor(row['task']['source'], dtype=torch.long),
            torch.tensor(normalized_hops(graph, row['task']['source'])),
            torch.tensor(projected), torch.tensor(mask))


class PolicyDataset(Dataset):
    def __init__(self, rows, graph, config):
        self.samples = []
        for row in rows:
            encoded = encode_observation(graph, row, config)
            action = row['expert_action']
            if not 0 <= action < len(graph) or not encoded[-1][action]:
                raise ValueError('Expert target is not feasible under the local observation')
            self.samples.append((*encoded, torch.tensor(action, dtype=torch.long)))
        if not self.samples:
            raise ValueError('Both train and validation records are required')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def validation(model, loader, device):
    total, correct, count = 0., 0, 0
    model.eval()
    with torch.no_grad():
        for *inputs, target in loader:
            logits = model(*(x.to(device) for x in inputs))
            target = target.to(device)
            total += torch.nn.functional.cross_entropy(logits, target, reduction='sum').item()
            correct += (logits.argmax(-1) == target).sum().item()
            count += len(target)
    return {'cross_entropy': total / count, 'accuracy': correct / count}


def train(input_path, output, graph, config, epochs=30, batch_size=256, seed=42, warm_start=None):
    if epochs < 1 or batch_size < 1:
        raise ValueError('Positive training epochs and batch size are required')
    torch.manual_seed(seed)
    rows = [json.loads(s) for s in Path(input_path).read_text(encoding='utf-8').splitlines() if s.strip()]
    if any(r['partition'] not in ('train', 'validation') for r in rows):
        raise ValueError('Test records cannot be used for policy training')
    train_rows = [r for r in rows if r['partition'] == 'train']
    validation_rows = [r for r in rows if r['partition'] == 'validation']
    train_keys = {(r['trajectory_id'], r['task']['id']) for r in train_rows}
    if train_keys & {(r['trajectory_id'], r['task']['id']) for r in validation_rows}:
        raise ValueError('Overlapping train/validation tasks')
    loaders = [DataLoader(PolicyDataset(part, graph, config), batch_size=batch_size, shuffle=(i == 0))
               for i, part in enumerate((train_rows, validation_rows))]
    model = TopologyAwarePolicy()
    if warm_start:
        saved = torch.load(warm_start, map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT or saved.get('kind') != 'policy' or saved['config'] != config.to_dict():
            raise ValueError('Incompatible warm-start checkpoint')
        model.load_state_dict(saved['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best = float('inf')
    for epoch in range(epochs):
        model.train()
        for *inputs, target in loaders[0]:
            logits = model(*(x.to(device) for x in inputs))
            loss = torch.nn.functional.cross_entropy(logits, target.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        metrics = validation(model, loaders[1], device)
        print(json.dumps({'epoch': epoch + 1, 'validation': metrics}))
        if metrics['cross_entropy'] < best:
            best = metrics['cross_entropy']
            torch.save({'format': FORMAT, 'kind': 'policy', 'config': config.to_dict(),
                        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'validation': metrics, 'seed': seed}, output)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--topology', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warm-start')
    args = parser.parse_args()
    train(args.input, args.output, load_topology(args.topology), Config.load(args.config), args.epochs, args.batch_size, args.seed, args.warm_start)


if __name__ == '__main__':
    main()
