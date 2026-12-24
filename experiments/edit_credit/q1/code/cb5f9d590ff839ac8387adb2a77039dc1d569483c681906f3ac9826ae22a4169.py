import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    ss = tl.sum(xf * xf, axis=0)
    denom = tl.sqrt(ss)
    denom = tl.where(denom == 0.0, 1.0, denom)
    xn = xf / denom
    # smallest value; on ties the lowest index wins (argmin semantics)
    val = tl.where(mask, xn, float("inf"))
    min_val = tl.min(val, axis=0)
    is_min = (val == min_val) & mask
    min_idx = tl.min(tl.where(is_min, offs, BLOCK_SIZE), axis=0)
    tl.store(OUT + row, min_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
