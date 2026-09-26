import argparse
import copy
import json
from collections import deque
from pathlib import Path

import torch

from config import FORMAT, TARGETS
from model import ConflictResolver, TopologyAwarePolicy
from physical import feasible_mask, reserve
from predictor_model import ResourcePredictorTCN
from train_policy import encode_observation
from topology import load_topology


class DemandPredictor:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT or saved.get('targets') != list(TARGETS) or saved.get('kind') != 'predictor':
            raise ValueError('Legacy duration checkpoints are incompatible; retrain direct-demand heads')
        self.user_map = saved['user_map']
        self.model = ResourcePredictorTCN(num_users=len(self.user_map) + 1)
        self.model.load_state_dict(saved['model'])
        self.model.eval()
        self.history = deque(maxlen=32)
        self.last_submit_time = -float('inf')

    @torch.no_grad()
    def predict(self, metadata):
        now = float(metadata['submit_time'])
        if not now >= self.last_submit_time:
            raise ValueError('Predictor metadata must follow cluster-wide submission order')
        priority, category, hour = metadata['priority'], metadata['scheduling_class'], metadata['submit_hour']
        if not isinstance(priority, int) or not 0 <= priority < 12 or not isinstance(category, int) or not 0 <= category < 4 or not 0 <= hour < 24:
            raise ValueError('Invalid submission metadata')
        token = (self.user_map.get(str(metadata['user_id']), 0), priority, category, hour / 24.)
        self.last_submit_time = now
        self.history.append(token)
        sequence = [self.history[0]] * (32 - len(self.history)) + list(self.history)
        arrays = [torch.tensor([[row[i] for row in sequence]], dtype=torch.long) for i in range(3)]
        hour_tensor = torch.tensor([[row[3] for row in sequence]], dtype=torch.float32).unsqueeze(-1)
        values, _ = self.model(*arrays, hour_tensor)
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite prediction')
        return dict(zip(TARGETS, values[0].tolist()))


class GLCCFInference:
    def __init__(self, policy_checkpoint, graph):
        from config import Config
        saved = torch.load(policy_checkpoint, map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT or saved.get('kind') != 'policy':
            raise ValueError('A paper-v2 policy checkpoint is required')
        self.config = Config(**saved['config'])
        self.graph = graph
        self.policy = TopologyAwarePolicy()
        self.policy.load_state_dict(saved['model'])
        self.policy.eval()
        self.memory = ConflictResolver(len(graph), self.config.decay, self.config.assignment_penalty)

    @torch.no_grad()
    def schedule(self, record):
        task, now = record['task'], record['time']
        wait = now - task['arrival_time']
        if wait < 0:
            raise ValueError('Decision time precedes original arrival')
        if wait >= self.config.sla_seconds:
            return {'status': 'expired', 'action': None, 'admission_wait_seconds': wait}
        mask = feasible_mask(self.graph, record['local_state'], task, self.config)
        if not mask.any():
            return {'status': 'waiting', 'action': None, 'admission_wait_seconds': wait}
        inputs = [value.unsqueeze(0) for value in encode_observation(self.graph, record, self.config)]
        logits = self.policy(*inputs)[0]
        logits = self.memory.adjust(logits, task['source'])
        if not torch.isfinite(logits[torch.tensor(mask)]).all():
            raise ValueError('Non-finite feasible logits')
        action = int(logits.argmax().item())
        self.memory.record_assignment(task['source'], action)
        return {'status': 'dispatched', 'action': action, 'arrival_time': task['arrival_time'],
                'dispatch_time': now, 'admission_wait_seconds': wait}


class AdmissionQueue:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pending = {}
        self.seen = set()
        self.last_time = -float('inf')
        self.expired = 0

    def submit(self, task):
        if task['id'] in self.seen:
            raise ValueError('Task IDs must be unique; retries retain their original arrival time')
        self.seen.add(task['id'])
        self.pending[task['id']] = copy.deepcopy(task)

    def dispatch_ready(self, now, local_states):
        if not self.last_time <= now < float('inf'):
            raise ValueError('State update times must be finite and monotonic')
        self.last_time = now
        states = copy.deepcopy(local_states)
        outcomes = []
        for key, task in list(self.pending.items()):
            if task['arrival_time'] > now:
                continue
            result = self.runtime.schedule({'task': task, 'time': now, 'local_state': states[task['source']]})
            result['task_id'] = key
            outcomes.append(result)
            if result['status'] == 'waiting':
                continue
            del self.pending[key]
            if result['status'] == 'expired':
                self.expired += 1
            else:
                for state in states.values():
                    target = result['action']
                    if state.get('observed', [True] * len(state['nodes']))[target]:
                        reserve(state, task, target)
        return outcomes, states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--topology', required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.input).read_text(encoding='utf-8'))
    runtime = GLCCFInference(args.policy, load_topology(args.topology))
    print(json.dumps(runtime.schedule(request)))


if __name__ == '__main__':
    main()
