import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        # exact operator semantics: roll on dims (0, 1)
        return torch.roll(x, shifts=self.shift, dims=(0, 1))
