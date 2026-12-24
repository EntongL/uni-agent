import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, K,
                         BS: tl.constexpr, NS: tl.constexpr):
    # Fixed grid of NS programs; each program loops over BS rows internally
    # (gridDim stays tiny, so the NPU coreDim launch constraint is satisfied).
    # Each tile is one full K-column row: X[base + i*K + c], contiguous along c.
    # Row reductions use vectorized tl.max / tl.sum over the K-element block.
    offs = tl.arange(0, BS)
    c = tl.arange(0, K)
    for t in tl.range(NS * BS * K, NS * K):
        base = t * K
        x = tl.load(X + base + c)                       # [K] real row elements
        xt = 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)        # tanh(x)
        mval = tl.max(xt, 0)                            # scalar: row max
        e = tl.exp(xt - mval)                           # [K]
        ssum = tl.sum(e, 0)                             # scalar: row sum
        y = e / ssum
        tl.store(Y + base + c, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        K = x.shape[1]
        N = x.numel() // K
        X = x.contiguous().view(N, K)
        Y = torch.empty_like(X)
        BS = 256
        NS = (N + BS - 1) // BS
        _tanh_softmax_kernel[(NS,)](X, Y, K, BS=BS, NS=NS)
        return Y.view(x.shape)
