import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_reduce_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    """Compute population std (unbiased=False) of X into Out (a [1] tensor).

    Two-pass reduction: first pass computes the mean, second pass the mean of
    squared deviations.  Handles an arbitrary element count by looping tiles
    with tl.num_programs(0) so a fixed grid of 256 programs works for any size.
    """
    base = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE

    # ---- pass 1: sum of x ----
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(base, n_elem, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0)
        s += x
    s = tl.sum(s, axis=0)

    # ---- pass 2: sum of (x - mean)^2 ----
    mean = s / n_elem
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(base, n_elem, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0)
        d = x - mean
        s2 += d * d
    s2 = tl.sum(s2, axis=0)

    var = s2 / n_elem
    std = tl.sqrt(var)

    tl.store(Out, std)


@triton.jit
def _all_kernel(X, Out):
    """torch.all on the (single) std value: True iff it is non-zero."""
    v = tl.load(X)
    r = v != 0
    tl.store(Out, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elem = x.numel()
        x = x.contiguous()

        # intermediate std, shape [1]
        std_out = torch.empty((1,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        _std_reduce_kernel[(256,)](x, std_out, n_elem, BLOCK_SIZE=BLOCK_SIZE)

        # torch.all(std) -> shape [1] bool
        all_out = torch.empty((1,), device=x.device, dtype=torch.bool)
        _all_kernel[(1,)](std_out, all_out)

        return all_out
