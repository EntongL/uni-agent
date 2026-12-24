import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # X is a 1-D contiguous view of the input tensor, length N.
    # Compute torch.std(X) (unbiased, N-1 denominator) then torch.all(std) == (std != 0).
    s1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for off in tl.range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += x
        s2 += x * x

    total = tl.sum(s1, axis=0)
    total2 = tl.sum(s2, axis=0)

    mean = total / N
    var = (total2 - N * mean * mean) / (N - 1)
    if var < 0:
        var = 0.0
    std = tl.sqrt(var)

    result = (std != 0.0)
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        n = x.numel()
        x1 = x.contiguous().view(-1)
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (1,)
        _std_all_kernel[grid](x1, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
