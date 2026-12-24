import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lsprod_part1_lse(Xp, LSEp, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    se = tl.sum(tl.exp(x - m), 0)
    lse = m + tl.log(se)
    tl.store(LSEp + row, lse)


@triton.jit
def _lsprod_part2_prod(Xp, LSEp, Outp, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    lse = tl.load(LSEp + row)
    lm = x - lse
    term_valid = tl.where(mask, lm, 1.0)
    abs_term = tl.abs(term_valid)
    is_zero = (abs_term == 0.0) & mask
    zero_present = tl.sum(tl.where(is_zero, 1.0, 0.0), 0)
    safe_abs = tl.where(abs_term == 0.0, 1.0, abs_term)
    logabs_sum = tl.sum(tl.where(mask, tl.log(safe_abs), 0.0), 0)
    prodabs = tl.exp(logabs_sum)
    negcount = tl.sum(tl.where((lm < 0) & mask, 1.0, 0.0), 0)
    nround = tl.math.rint(negcount)
    sgn = tl.where((nround % 2) == 0, 1.0, -1.0)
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
        lse = torch.empty((B,), device=x.device, dtype=torch.float32)
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _lsprod_part1_lse[(B,)](xf, lse, N, BLOCK_SIZE=BLOCK_SIZE)
        _lsprod_part2_prod[(B,)](xf, lse, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x.dtype)
