import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    """Compute torch.all(torch.std(x)) for x (a non-negative-variance tensor).

    torch.std uses the population (unbiased=False) variance:
        var = E[x^2] - E[x]^2   (always >= 0 for any finite input)
    We accumulate the sums in float64 to avoid the catastrophic cancellation
    that float32 two-pass arithmetic suffers on small-variance data, then clamp
    tiny negative round-off to 0 (variance is mathematically non-negative).
    torch.all(std) is True iff std > 0, i.e. iff the exact variance > 0.
    """
    base = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE

    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    for i in range(base, n_elem, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
        s1 += x
        s2 += x * x
    s1 = tl.sum(s1, axis=0)
    s2 = tl.sum(s2, axis=0)

    mean1 = s1 / n_elem
    mean2 = s2 / n_elem
    var = mean2 - mean1 * mean1
    var = tl.maximum(var, 0.0)
    r = var > 0.0
    tl.store(Out, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elem = x.numel()
        x = x.contiguous()

        out = torch.empty((1,), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        _std_all_kernel[(256,)](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)

        return out
