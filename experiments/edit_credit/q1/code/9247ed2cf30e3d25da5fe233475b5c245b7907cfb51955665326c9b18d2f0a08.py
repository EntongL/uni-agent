import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent

    def forward(self, x):
        z = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        t = torch.tanh(z)
        return t.pow(float(self.exponent))


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [128, 1024, 2]
