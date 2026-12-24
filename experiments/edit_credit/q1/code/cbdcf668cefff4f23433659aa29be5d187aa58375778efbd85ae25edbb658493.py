import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        w = self.linear.weight
        # exactly mirror the fp32 elementwise dot: float(x) @ float(w.T)
        acc = x.to(torch.float32) @ w.to(torch.float32).t()
        h = acc * torch.sigmoid(acc)
        h = torch.expm1(h)
        return h.to(x.dtype)
