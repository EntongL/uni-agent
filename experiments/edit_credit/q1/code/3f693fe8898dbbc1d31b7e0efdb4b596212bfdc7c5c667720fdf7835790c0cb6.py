import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    """Compute torch.all(torch.std(x)) for a tensor x, in a single kernel.

    torch.std uses the population (unbiased=False) standard deviation:
        var = mean((x - mean(x))^2)   (>= 0 for any finite input)
    We compute it with the numerically-stable two-pass, mean-centered formula
    in float32 (no float64, which the NPU cannot compile).  The result is
    torch.all(std) == (std > 0) == (var > 0), written to Out as a scalar
    (0-dim) bool tensor, matching the reference's torch.all(torch.std(x)).
    """
    base = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE

    # ---- pass 1: mean ----
    s = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(base, n_elem, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0)
        s += x
    mean = tl.sum(s, axis=0) / n_elem

    # ---- pass 2: mean of squared deviations ----
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(base, n_elem, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(X + offs, mask=mask, other=0.0)
        d = x - mean
        s2 += d * d
    var = tl.sum(s2, axis=0) / n_elem

    r = var > 0.0
    tl.store(Out, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elem = x.numel()
        x = x.contiguous()

        # 0-dim bool scalar, mirroring torch.all(torch.std(x)).
        out = torch.empty((), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        _std_all_kernel[(256,)](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)

        return out
