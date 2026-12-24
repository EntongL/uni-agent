import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        return F.prelu(torch.tanh(x), self.prelu.weight)
