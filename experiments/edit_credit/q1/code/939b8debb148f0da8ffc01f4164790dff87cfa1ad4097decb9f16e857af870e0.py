import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)
        self.input_features = input_features

    def forward(self, x):
        x = self.linear(x)
        x = F.tanh(x)
        x = F.gelu(x)
        return x
