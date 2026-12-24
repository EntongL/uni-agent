import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    # F.normalize for p == 2: x / max(norm, eps); norm = sqrt(sum x^2)
    s = tl.sum(x * x, 0)
    norm = tl.sqrt(s)
    eps = 1e-12
    nrm = tl.maximum(norm, eps)
    xn = x / nrm
    m = tl.where(mask, xn, float('inf'))
    mn = tl.min(m, 0)
    eq = (m == mn) & mask
    # argmin picks the first index achieving the minimum
    first = tl.min(tl.where(eq, offs, BLOCK_SIZE), 0)
    tl.store(out_ptr + row, first)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _norm_argmin_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
