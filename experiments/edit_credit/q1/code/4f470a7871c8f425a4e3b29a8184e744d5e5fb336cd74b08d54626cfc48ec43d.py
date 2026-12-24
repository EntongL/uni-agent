import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Reproduce the reference exactly with the same operators:
        #   torch.sign(x)  -> element in {-1, 0, 1}
        #   F.gelu(...)    -> exact gelu of that sign value
        # Because sign(x) takes only three discrete values, F.gelu yields the
        # identical result as the reference for every element.
        return F.gelu(torch.sign(x))
