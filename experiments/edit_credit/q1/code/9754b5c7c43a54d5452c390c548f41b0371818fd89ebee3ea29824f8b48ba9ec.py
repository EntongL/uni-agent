import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, p, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    p32 = tl.cast(p, tl.float32)
    # denom^p = sum(|x|^p); monotonic transform so argmin(normalized) == argmin(x^p)
    ap = tl.abs(x)
    xp = tl.where(ap > 0.0, tl.exp(p32 * tl.log(ap)), 0.0)
    denom_p = tl.sum(xp, axis=0)
    val = tl.where(denom_p > 0.0, xp / denom_p, xp)
    val = tl.where(mask, val, float("inf"))
    mn = tl.min(val, axis=0)
    eq = (val == mn) & mask
    idx = tl.where(eq, offs, BLOCK_SIZE)
    tl.store(out_ptr + row, tl.min(idx, axis=0))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _normalize_argmin_kernel[(M,)](x, out, N, self.p, BLOCK_SIZE=BLOCK_SIZE)
        return out
