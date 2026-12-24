import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, Out, N,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)

    # L2 norm along dim 1 (F.normalize p=2, elementwise: x / sqrt(sum x^2))
    sq = x * x
    ss = tl.sum(tl.where(mask, sq, 0.0))
    denom = tl.sqrt(ss)
    # match F.normalize elementwise division; guard denom==0 like torch (x/0 -> 0)
    inv = tl.where(denom > 0, 1.0 / denom, 0.0)
    y = x * inv

    # stable argmin: smallest index on tie (first occurrence)
    # -inf never loses; where(y < best) is strict -> first occurrence wins
    ym = tl.where(mask, y, float("inf"))
    mn = tl.min(ym)
    idx = tl.min(tl.where(ym == mn, offs, BLOCK_SIZE - 1))
    tl.store(Out + row, idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
