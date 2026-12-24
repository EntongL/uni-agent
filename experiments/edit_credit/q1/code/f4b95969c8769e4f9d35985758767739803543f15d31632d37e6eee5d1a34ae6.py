import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, P, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # p-norm over dim=1
    term = tl.where(mask, tl.abs(x), 0.0)
    pw = tl.pow(term, P)
    denom = tl.sqrt(tl.sum(pw, axis=0))
    denom = tl.where(denom > 0, denom, 1.0)

    # normalized elementwise (matches F.normalize: x / denom)
    xn = x / denom

    # argmin over dim=1 (stable: first index wins on ties)
    best_val = tl.full((), float("inf"), tl.float32)
    best_idx = tl.full((), -1, tl.int32)
    for i in tl.static_range(BLOCK_SIZE):
        cur = tl.sum(tl.where(offs == i, xn, 0.0), axis=0)
        is_first = (best_idx == -1) | (cur < best_val)
        best_val = tl.where(is_first, cur, best_val)
        best_idx = tl.where(is_first, i, best_idx)

    tl.store(OUT + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _norm_argmin_kernel[(M,)](x, out, self.p, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
