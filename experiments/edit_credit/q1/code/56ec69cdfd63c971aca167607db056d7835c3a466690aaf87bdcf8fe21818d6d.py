import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        x = torch.add(x, self.add_scalar)
        x = torch.histc(x, bins=10, min=0, max=1)
        return x


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
