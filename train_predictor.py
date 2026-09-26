import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import FORMAT, TARGETS
from predictor_model import ResourcePredictorTCN


class TraceSequenceDataset(Dataset):
    def __init__(self, frame, endpoints, user_map, seq_len=32):
        self.endpoints = list(endpoints)
        self.seq_len = seq_len
        self.users = torch.tensor([user_map.get(str(v), 0) for v in frame['user_id']], dtype=torch.long)
        self.priorities = torch.tensor(frame['priority'].to_numpy(), dtype=torch.long)
        self.classes = torch.tensor(frame['scheduling_class'].to_numpy(), dtype=torch.long)
        self.hours = torch.tensor(frame['submit_hour'].to_numpy() / 24.0, dtype=torch.float32)
        self.targets = torch.tensor(frame[list(TARGETS)].to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.endpoints)

    def __getitem__(self, index):
        end = self.endpoints[index]
        indices = torch.arange(end - self.seq_len + 1, end + 1).clamp_min(0)
        return self.users[indices], self.priorities[indices], self.classes[indices], self.hours[indices, None], self.targets[end]


def validate_frame(frame):
    required = ['submit_time', 'user_id', 'priority', 'scheduling_class', 'submit_hour', *TARGETS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing physical targets/metadata: {sorted(missing)}; duration is not an instruction label')
    numeric = frame[[c for c in required if c != 'user_id']].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (frame[list(TARGETS)].to_numpy() < 0).any():
        raise ValueError('Targets and metadata must be finite and targets nonnegative')
    if not frame['submit_time'].is_monotonic_increasing:
        raise ValueError('Rows must be chronological')
    for name, upper in [('priority', 12), ('scheduling_class', 4)]:
        values = frame[name].to_numpy()
        if ((values < 0) | (values >= upper) | (values != np.floor(values))).any():
            raise ValueError(f'Invalid categorical values: {name}')
    if not frame['submit_hour'].between(0, 24, inclusive='left').all():
        raise ValueError('submit_hour must be in [0, 24)')


def evaluate(model, loader, device):
    square = np.zeros(3)
    absolute = np.zeros(3)
    count = 0
    model.eval()
    with torch.no_grad():
        for *inputs, targets in loader:
            pred, _ = model(*(x.to(device) for x in inputs))
            delta = pred.cpu().double() - targets.double()
            square += delta.square().sum(0).numpy()
            absolute += targets.double().abs().sum(0).numpy()
            count += len(targets)
    rmse = np.sqrt(square / count)
    nrmse = 100 * rmse / np.maximum(absolute / count, 1e-12)
    return {'rmse': dict(zip(TARGETS, rmse.tolist())), 'nrmse_pct': dict(zip(TARGETS, nrmse.tolist())), 'macro_nrmse_pct': float(nrmse.mean())}


def train(csv_path, output, epochs=10, batch_size=256, seed=42, warm_start=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame = pd.read_csv(csv_path, dtype={'user_id': str})
    validate_frame(frame)
    if len(frame) < 10 or epochs < 1:
        raise ValueError('At least 10 records and one epoch are required')
    first, second = int(len(frame) * .7), int(len(frame) * .8)
    prior = torch.load(warm_start, map_location='cpu', weights_only=True) if warm_start else None
    if prior and (prior.get('format') != FORMAT or prior.get('targets') != list(TARGETS)):
        raise ValueError('Legacy checkpoints cannot be warm-started')
    user_map = prior['user_map'] if prior else {v: i + 1 for i, v in enumerate(sorted(set(frame.iloc[:first]['user_id'])))}
    scale = prior['loss_scale'] if prior else np.maximum(np.sqrt(np.mean(frame.iloc[:first][list(TARGETS)].to_numpy() ** 2, axis=0)), 1e-6).tolist()
    model = ResourcePredictorTCN(num_users=len(user_map) + 1)
    if prior:
        model.load_state_dict(prior['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    weights = 1 / torch.tensor(scale, device=device, dtype=torch.float32).square()
    loaders = [DataLoader(TraceSequenceDataset(frame, endpoints, user_map), batch_size=batch_size, shuffle=(i == 0), num_workers=0)
               for i, endpoints in enumerate((range(first), range(first, second), range(second, len(frame))))]
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    best = float('inf')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for *inputs, targets in loaders[0]:
            prediction, _ = model(*(x.to(device) for x in inputs))
            loss = ((prediction - targets.to(device)).square() * weights).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        metrics = evaluate(model, loaders[1], device)
        print(json.dumps({'epoch': epoch + 1, 'validation': metrics}))
        if metrics['macro_nrmse_pct'] < best:
            best = metrics['macro_nrmse_pct']
            torch.save({'format': FORMAT, 'kind': 'predictor', 'targets': list(TARGETS),
                        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'user_map': user_map, 'loss_scale': scale, 'seed': seed,
                        'train_end': first, 'validation_end': second, 'validation': metrics}, output)
    checkpoint = torch.load(output, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    metrics = evaluate(model, loaders[2], device)
    output.with_suffix(output.suffix + '.metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warm-start')
    args = parser.parse_args()
    train(args.csv, args.output, args.epochs, args.batch_size, args.seed, args.warm_start)


if __name__ == '__main__':
    main()
