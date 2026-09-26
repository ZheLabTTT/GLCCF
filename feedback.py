import copy
import threading


class FeedbackCoordinator:
    def __init__(self, deployed, refine_predictor, refresh_predictions, regenerate_labels, refine_policy, validate):
        self.deployed = dict(deployed)
        self.refine_predictor = refine_predictor
        self.refresh_predictions = refresh_predictions
        self.regenerate_labels = regenerate_labels
        self.refine_policy = refine_policy
        self.validate = validate
        self.records = []
        self.seen = set()
        self.lock = threading.Lock()
        self.update_lock = threading.Lock()
        self.rounds = 0
        self.threshold = 5000

    def append(self, execution_record):
        if execution_record.get('completed_at') is None:
            raise ValueError('Only post-execution records can enter feedback')
        key = execution_record['record_id']
        with self.lock:
            if key in self.seen:
                raise ValueError('Duplicate feedback record')
            self.records.append(copy.deepcopy(execution_record))
            self.seen.add(key)
            return len(self.records) >= self.threshold

    def update_if_ready(self):
        with self.update_lock:
            with self.lock:
                if len(self.records) < self.threshold:
                    return False
                batch = copy.deepcopy(self.records[:self.threshold])
                current = dict(self.deployed)
            predictor = self.refine_predictor(batch, warm_start=current['predictor'])
            refreshed = self.refresh_predictions(batch, predictor=predictor)
            labels = self.regenerate_labels(refreshed)
            policy = self.refine_policy(labels, warm_start=current['policy'])
            candidate = {'predictor': predictor, 'policy': policy}
            if predictor == current['predictor'] or policy == current['policy']:
                raise ValueError('Update callbacks must write new checkpoints, not overwrite deployed weights')
            if not self.validate(candidate):
                return False
            with self.lock:
                self.deployed = candidate
                del self.records[:self.threshold]
                self.rounds += 1
            return True
