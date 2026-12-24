import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, OUT, p, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    # xp = |x|^p  (avoids tensor ** float which fails on this backend)
    xp = tl.exp2(tl.log2(tl.abs(x)) * p)
    norm = tl.exp2(tl.log2(tl.sum(xp, axis=0)) * (1.0 / p))
    xn = x / norm
    min_val = tl.min(tl.where(mask, xn, float("inf")), axis=0)
    idx_min = tl.min(tl.where((xn == min_val) & mask, offs, N), axis=0)
    tl.store(OUT + row, idx_min.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, self.p, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
