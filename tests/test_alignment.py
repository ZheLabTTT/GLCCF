import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config, FORMAT, TARGETS
from feedback import FeedbackCoordinator
from hho_labeler import danger, fit_bounds, label_records, rollout, suffix
from inference import AdmissionQueue, DemandPredictor, GLCCFInference
from model import ConflictResolver, TopologyAwarePolicy
from physical import completion_time, feasible_mask
from predictor_model import Chomp1d, ResourcePredictorTCN
from prepare_targets import convert
from train_policy import encode_observation, train as train_policy
from train_predictor import TraceSequenceDataset, train as train_predictor


torch.set_num_threads(1)


def fixture():
    graph = nx.path_graph(3)
    nx.set_edge_attributes(graph, .01, 'weight')
    state = {'nodes': [{'capacity_mips': 1000., 'capacity_mb': 1000., 'cpu_util': .2, 'memory_util': .1, 'active': True} for _ in range(3)],
             'delays_s': [0., .01, .02], 'observed': [True] * 3}
    task = {'id': '0', 'source': 0, 'arrival_time': 0., 'prediction': {'cpu_mips': 100., 'memory_mb': 100., 'instruction_length_mi': 200.}}
    row = {'trajectory_id': 'a', 'partition': 'train', 'time': 1., 'task': task,
           'global_state': copy.deepcopy(state), 'local_state': copy.deepcopy(state)}
    return graph, Config(10., 1.), row


class AlignmentTests(unittest.TestCase):
    def test_targets_and_chomp(self):
        raw = pd.DataFrame({'real_duration': [2., 1000.], 'real_cpu_mean': [.5, 0.], 'real_mem_mean': [.25, .5]})
        data = convert(raw, 1000., 4096., 1000.)
        np.testing.assert_allclose(data[list(TARGETS)].to_numpy(), [[500., 1024., 1000.], [0., 2048., 600.]])
        self.assertNotIn('real_duration', data)
        x = torch.ones(1, 2, 3)
        self.assertEqual(Chomp1d(0)(x).shape, x.shape)
        model = ResourcePredictorTCN(num_users=3).eval()
        values, _ = model(torch.ones(1, 32, dtype=torch.long), torch.zeros(1, 32, dtype=torch.long), torch.zeros(1, 32, dtype=torch.long), torch.zeros(1, 32, 1))
        self.assertTrue((values > 0).all())
        self.assertEqual(tuple(values.shape), (1, 3))

    def test_causal_padding(self):
        frame = pd.DataFrame({'user_id': ['a', 'b', 'a'], 'priority': [1, 2, 3], 'scheduling_class': [0, 0, 0], 'submit_hour': [0., 1., 2.], **{k: [1., 2., 3.] for k in TARGETS}})
        dataset = TraceSequenceDataset(frame, range(3), {'a': 1, 'b': 2})
        self.assertEqual(len(dataset), 3)
        self.assertTrue((dataset[0][0] == 1).all())
        self.assertEqual(dataset[1][0][-1].item(), 2)
        self.assertTrue((dataset[1][0][:-1] == 1).all())

    def test_causal_convolution(self):
        model = ResourcePredictorTCN(num_users=3).eval()
        x = torch.randn(1, model.input_size, 32)
        altered = x.clone()
        altered[:, :, 20:] += 100
        torch.testing.assert_close(model.tcn(x)[:, :, :20], model.tcn(altered)[:, :, :20])

    def test_physical_constraints(self):
        graph, config, row = fixture()
        state, task = row['global_state'], row['task']
        self.assertAlmostEqual(completion_time(state, task, 0, 1., config), 1 + 200 / (1000 * (.7 + config.epsilon) ** 2))
        state['nodes'][1]['memory_util'] = .95
        state['nodes'][2]['cpu_util'] = .95
        self.assertEqual(feasible_mask(graph, state, task, config).tolist(), [True, False, False])
        graph.remove_edge(0, 1)
        state['nodes'][1]['memory_util'] = .1
        self.assertFalse(feasible_mask(graph, state, task, config)[1])

    def test_fitness_and_offline_boundary(self):
        graph, config, row = fixture()
        raw, projected = rollout(graph, row, 0, [], config)
        self.assertAlmostEqual(raw[1], np.std([.3, .2, .2]))
        self.assertAlmostEqual(danger(np.array([.85, .9, .1]), config), np.expm1(1) + np.expm1(2))
        records = [row, copy.deepcopy(row)]
        records[1]['partition'] = 'validation'
        self.assertEqual(suffix(records, 0, 5), [])
        bounds = fit_bounds(graph, records, config)
        changed = copy.deepcopy(records)
        changed[1]['global_state']['delays_s'] = [1e8] * 3
        self.assertEqual(bounds, fit_bounds(graph, changed, config))
        labeled = label_records(graph, [row], bounds, config)
        self.assertNotIn('global_state', labeled[0])
        self.assertIn(labeled[0]['expert_action'], labeled[0]['evaluated_fitness'])

    def test_policy_masks_and_memory(self):
        graph, config, row = fixture()
        row['local_state']['nodes'][1]['active'] = False
        inputs = [v.unsqueeze(0) for v in encode_observation(graph, row, config)]
        model = TopologyAwarePolicy().eval()
        logits = model(*inputs)
        self.assertEqual(logits.softmax(-1)[0, 1].item(), 0.)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        inputs[-1].zero_()
        with self.assertRaises(ValueError):
            model(*inputs)
        memory = ConflictResolver(3)
        memory.record_assignment(0, 2)
        self.assertAlmostEqual(memory.pending[0, 2].item(), .6)
        self.assertEqual(memory.pending[1].sum().item(), 0.)

    def test_admission_expiry_and_reservation(self):
        graph, config, row = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'policy.pt'
            torch.save({'format': FORMAT, 'kind': 'policy', 'config': config.to_dict(), 'model': TopologyAwarePolicy().state_dict()}, checkpoint)
            runtime = GLCCFInference(checkpoint, graph)
            blocked = copy.deepcopy(row['local_state'])
            for node in blocked['nodes']:
                node['active'] = False
            queue = AdmissionQueue(runtime)
            queue.submit(row['task'])
            outcomes, _ = queue.dispatch_ready(1., {0: blocked})
            self.assertEqual(outcomes[0]['status'], 'waiting')
            outcomes, _ = queue.dispatch_ready(10., {0: blocked})
            self.assertEqual(outcomes[0]['status'], 'expired')
            self.assertEqual(queue.expired, 1)
            row['task']['id'] = 'next'
            row['task']['arrival_time'] = 11.
            queue.submit(row['task'])
            outcomes, state = queue.dispatch_ready(12., {0: row['local_state']})
            self.assertEqual(outcomes[0]['admission_wait_seconds'], 1.)
            target = outcomes[0]['action']
            self.assertAlmostEqual(state[0]['nodes'][target]['cpu_util'], .3)

    def test_feedback_threshold_and_warm_start(self):
        calls = []
        def predictor(batch, warm_start):
            calls.append(('predictor', warm_start, len(batch)))
            return 'predictor-new'
        def refresh(batch, predictor):
            calls.append(('refresh', predictor))
            return batch
        def labels(batch):
            calls.append(('labels', len(batch)))
            return batch
        def policy(batch, warm_start):
            calls.append(('policy', warm_start))
            return 'policy-new'
        manager = FeedbackCoordinator({'predictor': 'predictor-old', 'policy': 'policy-old'}, predictor, refresh, labels, policy, lambda candidate: True)
        for i in range(4999):
            self.assertFalse(manager.append({'record_id': str(i), 'completed_at': i}))
        self.assertFalse(manager.update_if_ready())
        self.assertTrue(manager.append({'record_id': 'last', 'completed_at': 5000}))
        self.assertTrue(manager.update_if_ready())
        self.assertEqual(calls[0], ('predictor', 'predictor-old', 5000))
        self.assertEqual(calls[-1], ('policy', 'policy-old'))
        self.assertEqual(manager.rounds, 1)

    def test_synthetic_training_smoke(self):
        graph, config, row = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = pd.DataFrame({'submit_time': range(20), 'user_id': ['a'] * 20, 'priority': [1] * 20, 'scheduling_class': [0] * 20, 'submit_hour': [1.] * 20, **{k: np.arange(20) + 1. for k in TARGETS}})
            data.to_csv(folder / 'trace.csv', index=False)
            metrics = train_predictor(folder / 'trace.csv', folder / 'pred.pt', epochs=1, batch_size=8)
            self.assertEqual(set(metrics['rmse']), set(TARGETS))
            predictor = DemandPredictor(folder / 'pred.pt')
            self.assertEqual(set(predictor.predict({'submit_time': 1., 'user_id': 'a', 'priority': 1, 'scheduling_class': 0, 'submit_hour': 1.})), set(TARGETS))
            labeled = dict(row, expert_action=0)
            validation = copy.deepcopy(labeled)
            validation['partition'] = 'validation'
            validation['task']['id'] = 'v'
            (folder / 'labels.jsonl').write_text('\n'.join(json.dumps(x) for x in [labeled, validation]), encoding='utf-8')
            train_policy(folder / 'labels.jsonl', folder / 'policy.pt', graph, config, epochs=1, batch_size=2)
            runtime = GLCCFInference(folder / 'policy.pt', graph)
            self.assertEqual(runtime.schedule(row)['status'], 'dispatched')


if __name__ == '__main__':
    unittest.main()
