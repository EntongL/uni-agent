import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    if P == 2:
        # L2 norm: sqrt(sum x^2)  ->  rsqrt for reciprocal
        ss = tl.sum(x * x)
        inv_norm = tl.math.rsqrt(ss)
        norm = x * inv_norm
    elif P == 1:
        s = tl.sum(tl.abs(x))
        norm = x / s
    else:
        # generic fallback: |x|^p via exp2/log2 identity
        ap = tl.abs(x)
        powp = tl.exp2(tl.log2(ap + 1e-12) * P)
        s = tl.sum(powp)
        inv_p = 1.0 / P
        norm = x / tl.exp2(tl.log2(s + 1e-12) * inv_p)

    # argmin: first index of the minimum value (matches torch argmin)
    mn = tl.min(norm)
    is_min = (norm == mn)
    first = tl.min(tl.where(is_min, offs, N))
    tl.store(OUT + row, first)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        Pi = int(round(self.p))
        _norm_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE, P=Pi)
        return out
