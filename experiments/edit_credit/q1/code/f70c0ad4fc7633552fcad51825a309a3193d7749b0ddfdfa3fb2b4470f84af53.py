import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, BLK: tl.constexpr):
    o = tl.arange(0, BLK)
    x = tl.load(X + o)
    tl.store(OUT + o, (x == float("inf")) | (x == float("-inf")))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool)
        BLK = 256
        _isinf_kernel[(x.numel() // BLK,)](x, out, BLK=BLK)
        return out
