import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(X, Out, threshold, multiplier, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    cond = x >= threshold
    out = tl.where(cond, multiplier, 0.0)
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def _ge_mul_scalar_kernel(X, Out, threshold, multiplier):
    x = tl.load(X)
    cond = x >= threshold
    out = tl.where(cond, multiplier, 0.0)
    tl.store(Out, out)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = float(threshold)
        self.multiplier = float(multiplier)

    def forward(self, x):
        threshold = float(self.threshold)
        multiplier = float(self.multiplier)
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n == 1:
            _ge_mul_scalar_kernel[(1,)](x, out, threshold, multiplier)
        else:
            BLOCK_SIZE = 1024
            NUM_PROGRAMS = 256
            _ge_mul_kernel[(NUM_PROGRAMS,)](x, out, threshold, multiplier, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
