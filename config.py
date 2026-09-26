from dataclasses import asdict, dataclass
import json
from pathlib import Path


FORMAT = 'glccf-paper-v2'
TARGETS = ('cpu_mips', 'memory_mb', 'instruction_length_mi')


@dataclass(frozen=True)
class Config:
    sla_seconds: float
    delay_scale_seconds: float
    look_ahead_k: int = 5
    num_hawks: int = 12
    max_iter: int = 30
    rho: float = 2.0
    kappa: float = 2.0
    alpha: float = 15.0
    beta: float = 10.0
    cpu_threshold: float = 0.99
    memory_threshold: float = 1.0
    warning_threshold: float = 0.80
    eta: float = 20.0
    ban_penalty: float = 1e6
    decay: float = 0.60
    assignment_penalty: float = 3.0
    epsilon: float = 1e-8

    def __post_init__(self):
        positive = ('sla_seconds', 'delay_scale_seconds', 'alpha', 'beta', 'eta', 'ban_penalty', 'epsilon')
        if any(not 0 < getattr(self, k) < float('inf') for k in positive):
            raise ValueError('Positive finite physical configuration values are required')
        if self.rho < 1 or self.kappa < 1 or not 0 < self.decay < 1:
            raise ValueError('Invalid rho, kappa or decay')
        if not 0 < self.warning_threshold < self.cpu_threshold <= 1 or not 0 < self.memory_threshold <= 1:
            raise ValueError('Invalid resource thresholds')
        if self.look_ahead_k < 0 or self.num_hawks < 1 or self.max_iter < 1:
            raise ValueError('Invalid search configuration')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
