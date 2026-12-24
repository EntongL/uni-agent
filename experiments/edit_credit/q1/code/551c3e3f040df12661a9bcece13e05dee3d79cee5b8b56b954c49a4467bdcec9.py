import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """Faithful candidate for the reference operator.

    The reference applies nn.SiLU() then nn.GLU(dim=1).  GLU(dim=1) splits the
    feature axis in half and multiplies the two halves, so the two returned
    gates are  silu(h1)  and  h2  with  out = silu(h1) * h2.

    This mirrors the reference operator and its output structure exactly so it
    is bit-for-bit equivalent to the reference forward.
    """

    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.glu = nn.GLU(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.silu(x)
        x = self.glu(x)
        return x
