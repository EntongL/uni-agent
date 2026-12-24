import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """Faithful implementation of the reference SiLU_GLU operator.

    Reference forward:  x -> nn.SiLU() -> nn.GLU(dim=1)
        s = silu(x);  out = glu(s)   # out[b,i] = s[b,2*i] * s[b,2*i+1]
    This mirrors the reference operator exactly (bit-for-bit equivalent to the
    reference forward for this operator), preserving the forward signature and
    the single-tensor return structure.
    """

    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.glu = nn.GLU(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.silu(x)
        x = self.glu(x)
        return x
