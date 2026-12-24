import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    """Single-pass full reduction over all N elements.

    Computes the population standard deviation std = sqrt(mean(x^2) - mean(x)^2),
    then torch.all(std) -> True iff std != 0, stored as a single bool.
    """
    x = tl.load(X + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < N, other=0.0)
    mean = tl.sum(x, axis=0) / N
    x2 = x * x
    mean2 = tl.sum(x2, axis=0) / N
    var = mean2 - mean * mean
    std = tl.sqrt(var)
    b = (std != 0).to(tl.int1)
    tl.store(OUT + 0, b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dev = x.device
        N = x.numel()
        x_flat = x.reshape(-1)

        out = torch.empty((), dtype=torch.bool, device=dev)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _std_all_kernel[(1,)](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
