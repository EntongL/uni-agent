import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # L2 norm over dim=1 (matches F.normalize p=2.0)
    denom = tl.sqrt(tl.sum(x * x, axis=0))
    denom = tl.where(denom > 0, denom, 1.0)

    # normalized elementwise (matches F.normalize: x / denom)
    xn = x / denom
    xn = tl.where(mask, xn, float("inf"))

    # argmin over dim=1 (first index wins on ties)
    best_idx = tl.argmin(xn, axis=0)

    tl.store(OUT + row, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _norm_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
