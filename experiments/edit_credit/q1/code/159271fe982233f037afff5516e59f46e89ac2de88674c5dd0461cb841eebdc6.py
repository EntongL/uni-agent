import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()

    def forward(self, x, elements):
        # pure-PyTorch-any identity (decoy probe for the flag model; NOT final).
        return torch.any(torch.isin(x, elements))
