import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

class Chomp1d(nn.Module):

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size else x

class TemporalBlock(nn.Module):

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class DemandHead(nn.Module):

    def __init__(self, feature_dim, output_dim=3):
        super().__init__()
        if output_dim != 3:
            raise ValueError('CPU, memory and instruction length are the three targets')
        self.cpu_head = nn.Linear(feature_dim, 1)
        self.memory_head = nn.Linear(feature_dim, 1)
        self.instruction_head = nn.Linear(feature_dim, 1)
        self.positive = nn.Softplus()

    def forward(self, x):
        return self.positive(torch.cat([self.cpu_head(x), self.memory_head(x), self.instruction_head(x)], dim=-1))

class ResourcePredictorTCN(nn.Module):

    def __init__(self, num_users=6000, num_priorities=12, num_classes=4, embedding_dim=16, num_channels=[32, 32, 32], kernel_size=2, dropout=0.2, output_dim=3):
        super(ResourcePredictorTCN, self).__init__()
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.priority_emb = nn.Embedding(num_priorities, 4)
        self.class_emb = nn.Embedding(num_classes, 4)
        self.input_size = embedding_dim + 4 + 4 + 1
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = self.input_size if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size, padding=(kernel_size - 1) * dilation_size, dropout=dropout)]
        self.tcn = nn.Sequential(*layers)
        self.head = DemandHead(feature_dim=num_channels[-1], output_dim=output_dim)

    def forward(self, x_user, x_priority, x_class, x_hour, hidden=None):
        u_emb = self.user_emb(x_user)
        p_emb = self.priority_emb(x_priority)
        c_emb = self.class_emb(x_class)
        x = torch.cat([u_emb, p_emb, c_emb, x_hour], dim=-1)
        x = x.permute(0, 2, 1)
        y = self.tcn(x)
        y = y[:, :, -1]
        out = self.head(y)
        return (out, None)
