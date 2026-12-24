import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_row_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    """One program per row. Compute relu(x) then an inclusive cumsum along the
    feature axis (dim=1). Row length N is a power of two <= BLOCK_SIZE."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    y = tl.cumsum(x, 0)
    tl.store(OUT + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_cumsum_row_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
