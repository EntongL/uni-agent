import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, Y, N, C, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    # Load the full [N, C] tensor as one 2D block, apply cos, then do an
    # inclusive cumulative sum along dim 0 (rows) -- identical to
    # torch.cumsum(torch.cos(x), dim=0).
    r = tl.arange(0, BLOCK_N)
    c = tl.arange(0, BLOCK_C)
    rmask = r < N
    cmask = c < C
    mask = rmask[:, None] & cmask[None, :]

    x = tl.load(X + r[:, None] * C + c[None, :], mask=mask, other=0.0)
    y = tl.cumsum(tl.cos(x), axis=0)
    tl.store(Y + r[:, None] * C + c[None, :], y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_C = triton.next_power_of_2(C)
        _cos_cumsum_kernel[(1,)](x, y, N, C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return y
