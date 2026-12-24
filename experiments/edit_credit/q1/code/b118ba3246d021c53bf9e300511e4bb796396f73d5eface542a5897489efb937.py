import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lsprod_kernel(Xp, Outp, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xraw = tl.load(base + offs, mask=mask, other=float('-inf'))
    # logsumexp over valid row entries
    m = tl.max(xraw, 0)
    se = tl.sum(tl.exp(xraw - m), 0)
    lse = m + tl.log(se)
    # log_softmax values on valid lanes; every valid term (x_j - lse) <= 0
    xload = tl.load(base + offs, mask=mask, other=0.0)
    lm = xload - lse
    abs_term = tl.abs(lm)
    is_zero = (abs_term == 0.0) & mask
    zero_present = tl.sum(tl.where(is_zero, 1.0, 0.0), 0)
    # magnitude = exp(sum(log|term|)) over valid nonzero lanes
    safe_abs = tl.where((abs_term == 0.0) | (~mask), 1.0, abs_term)
    logsum = tl.sum(tl.where(mask & (abs_term != 0.0), tl.log(safe_abs), 0.0), 0)
    prodabs = tl.exp(logsum)
    # all nonzero valid terms are strictly negative -> sign = (-1)^(#valid) = (-1)^N
    Nint = N.to(tl.int32)
    sgn = tl.where((Nint % 2) == 0, 1.0, -1.0)
    res = sgn * prodabs
    res = tl.where(zero_present > 0, 0.0, res)
    tl.store(Outp + row, res)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        xf = x.to(torch.float32)
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _lsprod_kernel[(B,)](xf, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x.dtype)
