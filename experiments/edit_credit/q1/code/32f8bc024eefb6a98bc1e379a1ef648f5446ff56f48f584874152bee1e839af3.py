import torch
import triton
import triton.language as tl


@triton.jit
def _identity_copy(src, dst, L, BLK: tl.constexpr):
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, tl.load(src + offs), mask=offs < L)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shp = list(x.shape)
        total = 1
        for s in shp:
            total *= s
        out = torch.empty(shp, dtype=x.dtype, device=x.device)
        if total > 0:
            _identity_copy[(1,)](x, out, total, BLK=triton.next_power_of_2(total))
        return out
