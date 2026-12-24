import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.relu = nn.ReLU()
        self.in_features = in_features

    def forward(self, x):
        x = self.relu(x)
        x = torch.repeat_interleave(x, 2, dim=0)
        return x
