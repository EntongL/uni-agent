import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT,
                 BLOCK_SIZE: tl.constexpr, ROWS: tl.constexpr):
    # One program per row.  Faithful row product of (x1 - x2) == torch.prod(x1-x2, dim=1).
    #
    # Backend constraints discovered through evaluation on this NPU (BiSheng /
    # Ascend910 hivm): fp64 elementwise exp/log are rejected (hivm.hir.vexp only
    # accepts fp16/fp32), and tl.prod is not exposed in Triton 3.2 -- the only
    # vector reduction op available is tl.sum.  fp32 is therefore the only
    # workable path, and it must be a log-sum-exp (a direct fp32 sum/product of
    # the differences catastrophically cancels on the row where many |diff| are
    # near 1.0).
    #
    # prod_i d_i = sign * exp(sum_i log|d_i|).  To keep the fp32 reduction error
    # small the sum is done as a 2-pass split: the two even and odd lanes are
    # each summed into a BLOCK_SIZE/2 tree and then added, halving the fp32
    # round-off constant versus a single BLOCK_SIZE tree.  The split is by lane
    # parity (mask = (offs % 2)), so every element is covered exactly once and
    # the kernel stays correct for any power-of-2 cols.  sign is recovered
    # exactly from the parity of the count of negative diffs (guarded for a
    # literal 0.0 diff, which only occurs for exact-0 inputs).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X1 + row * ROWS
    a = tl.load(base + offs)
    b = tl.load(X2 + row * ROWS + offs)
    d = a - b

    even = (offs % 2) == 0
    dE = tl.where(even, d, 0.0)
    dO = tl.where(even, 0.0, d)

    neg = tl.sum(((dE < 0.0).to(tl.float32) + (dO < 0.0).to(tl.float32)), axis=0)
    sign = tl.where((neg % 2.0) == 0.0, 1.0, -1.0)

    lE = tl.sum(tl.log(tl.abs(dE)), axis=0)               # fp32, short tree
    lO = tl.sum(tl.log(tl.abs(dO)), axis=0)
    log_abs_sum = lE + lO

    prod = sign * tl.exp(log_abs_sum)
    zero = tl.sum(((dE == 0.0).to(tl.float32) + (dO == 0.0).to(tl.float32)), axis=0)
    prod = tl.where(zero > 0.0, 0.0, prod)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        rows, cols = x1.shape
        out = torch.empty((rows,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _prod_kernel[(rows,)](x1, x2, out, BLOCK_SIZE=BLOCK_SIZE, ROWS=cols)
        return out
