import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(X, OUT, N, p, inv_p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)
    # p-norm over the row: (sum |x|^p)^(1/p)
    ap = tl.abs(x)
    powp = tl.math.powf(ap, p)
    s = tl.sum(powp)
    denom = tl.math.powf(s, inv_p)
    norm = x / denom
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
        p = float(self.p)
        _norm_argmin_kernel[(M,)](x, out, N, p, 1.0 / p, BLOCK_SIZE=BLOCK_SIZE)
        return out
