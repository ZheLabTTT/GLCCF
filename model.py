import math
import torch
from torch import nn
from torch.nn import functional as F


class TopologyAwareAttention(nn.Module):
    def __init__(self, hidden_dim=64, num_heads=2):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError('hidden_dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.raw_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(self.head_dim ** -.5))))

    def forward(self, x, bias, mask):
        batch, nodes, hidden = x.shape
        q, k, v = [layer(x).reshape(batch, nodes, self.num_heads, self.head_dim).transpose(1, 2)
                   for layer in (self.query, self.key, self.value)]
        score = F.softplus(self.raw_temperature) * (q @ k.transpose(-2, -1))
        score = score + bias[:, None, None, :]
        score = score.masked_fill(~mask[:, None, None, :], -torch.inf)
        attention = score.softmax(-1)
        return self.output((attention @ v).transpose(1, 2).reshape(batch, nodes, hidden))


class TopologyAwareEncoderLayer(nn.Module):
    def __init__(self, hidden_dim=64, num_heads=2, dropout=.1):
        super().__init__()
        self.attention = TopologyAwareAttention(hidden_dim, num_heads)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, bias, mask):
        x = x + self.dropout(self.attention(self.norm1(x), bias, mask))
        return x + self.dropout(self.ffn(self.norm2(x)))


class TopologyAwarePolicy(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=64, num_heads=2, num_layers=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.gamma_hop = nn.Parameter(torch.tensor(.5))
        self.gamma_delay = nn.Parameter(torch.tensor(.5))
        self.gamma_util = nn.Parameter(torch.tensor(.5))
        self.layers = nn.ModuleList([TopologyAwareEncoderLayer(hidden_dim, num_heads) for _ in range(num_layers)])
        self.source_projection = nn.Linear(hidden_dim, hidden_dim)
        self.candidate_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, features, source, normalized_hops, projected_utilization, feasible):
        if not feasible.any(dim=-1).all():
            raise ValueError('Empty feasible sets must enter admission waiting, not softmax')
        if features.ndim != 3 or features.shape[-1] != 9:
            raise ValueError('Expected [batch, nodes, 9] features')
        bias = -self.gamma_hop.abs() * normalized_hops - self.gamma_delay.abs() * features[:, :, 0] - self.gamma_util.abs() * projected_utilization.square()
        x = self.embedding(features)
        for layer in self.layers:
            x = layer(x, bias, feasible)
        source_hidden = x[torch.arange(len(x), device=x.device), source]
        joint = torch.tanh(self.candidate_projection(x) + self.source_projection(source_hidden)[:, None, :])
        return self.output(joint).squeeze(-1).masked_fill(~feasible, -torch.inf)


class ConflictResolver:
    def __init__(self, num_nodes, decay=.60, penalty_weight=3.0):
        self.pending = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        self.decay = decay
        self.penalty_weight = penalty_weight

    def adjust(self, logits, source):
        return logits - self.penalty_weight * self.pending[source].to(logits.device)

    def record_assignment(self, source, target):
        self.pending[source, target] += 1
        self.pending[source] *= self.decay

    def reset(self):
        self.pending.zero_()
