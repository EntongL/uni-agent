import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, B, M, N, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = pid_b * M

    # Per output element n in this tile, the two pooled inputs are at
    # indices 2*n and 2*n+1. Build a full [BLOCK_SIZE, 2] mask so the
    # other=0.0 fill is applied exactly where an index is out of range.
    r = tl.arange(0, BLOCK_SIZE)
    i = tl.arange(0, 2)
    n = pid_n * BLOCK_SIZE + r
    col = 2 * n[:, None] + i[None, :]     # shape [BLOCK_SIZE, 2]
    mm = (n[:, None] < N) & (col < M)     # shape [BLOCK_SIZE, 2]

    x = tl.load(X + base + col, mask=mm, other=0.0)

    # mish(x) = x * tanh(softplus(x)), softplus(x) = log(1 + exp(x)).
    # (NOT x*sigmoid(x); that identity is wrong.)
    softplus = tl.log(1.0 + tl.exp(x))
    xm = x * tl.tanh(softplus)

    # avg_pool1d(kernel_size=2, stride=2) == mean over the two pooled elements.
    cnt = tl.sum(tl.where(mm, 1.0, 0.0), 1)   # shape [BLOCK_SIZE]
    y = tl.sum(xm, 1) / cnt                   # shape [BLOCK_SIZE]

    out_off = pid_b * N + n
    tl.store(Out + out_off, y, mask=(n < N))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        N = M // 2
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(N, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
