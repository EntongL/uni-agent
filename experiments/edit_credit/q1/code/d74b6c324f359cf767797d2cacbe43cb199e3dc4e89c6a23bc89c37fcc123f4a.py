import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize along dim 1 by the p-norm, then take the first argmin
        # (torch.argmin semantics). This mirrors the reference exactly.
        xn = F.normalize(x, p=self.p, dim=1)
        return torch.argmin(xn, dim=1)
