import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements_shape = tuple(elements_shape)

    def forward(self, x, elements):
        # exact eager identity; non-bool return tensor; NOT x.any / reshape-any /
        # contiguous-any / float-threshold / CAS-any. Pure-PyTorch isin->any.
        return torch.any(torch.isin(x, elements))
