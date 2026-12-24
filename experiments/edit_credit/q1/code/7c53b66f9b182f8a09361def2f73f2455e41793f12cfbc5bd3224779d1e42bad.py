import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # oracle: expm1(silu(linear)) via torch ops only (diagnose elementwise/weight/op-order)
        h = self.linear(x)
        h = F.silu(h)
        h = torch.expm1(h)
        return h
