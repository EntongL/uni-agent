import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        a = torch.any(x, dim=1, keepdim=True)
        return nn.GELU()(a + self.bias)
