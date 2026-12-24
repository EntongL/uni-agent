import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, B, M, N, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = pid_b * M

    # Load a flat contiguous run of 2*BLOCK_SIZE elements starting at the
    # even index of the first pooled pair in this n-tile. mask == (idx < M)
    # is exactly "valid", so other=0.0 never contaminates a pooled mean.
    idx = base + 2 * pid_n * BLOCK_SIZE + tl.arange(0, 2 * BLOCK_SIZE)
    m = idx < M
    x = tl.load(X + idx, mask=m, other=0.0)

    # mish(x) = x * sigmoid(x), sigmoid(x) = 1 / (1 + exp(-x)).
    xm = x * (1.0 / (1.0 + tl.exp(-x)))

    # Reshape to [BLOCK_SIZE, 2]: row r holds the two elements pooled into
    # output element (pid_n*BLOCK_SIZE + r). Reduce over the 2-wide axis.
    x2 = tl.reshape(xm, (BLOCK_SIZE, 2))
    m2 = tl.reshape(tl.where(m, 1.0, 0.0), (BLOCK_SIZE, 2))
    s = tl.sum(x2, 1)
    valid = tl.sum(m2, 1)
    y = s / valid  # shape [BLOCK_SIZE]

    out_off = pid_b * N + pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(Out + out_off, y, mask=(out_off < B * N))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        N = M // 2
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (B, triton.cdiv(N, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
