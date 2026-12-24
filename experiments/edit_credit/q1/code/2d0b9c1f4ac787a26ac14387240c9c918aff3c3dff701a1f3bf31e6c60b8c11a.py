import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Y,
                           N, C,
                           sx0, sx1, sy0, sy1,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_m = offs_m < N

    # Channel-major contiguous tensor: element (m, c) at offs_m * sx0 + c * sx1.
    # Pooling pairs consecutive channels c and c+1.
    base = offs_m * sx0
    x0 = tl.load(X + base + pid_n * sx1, mask=mask_m, other=0.0)
    x1 = tl.load(X + base + (pid_n + 1) * sx1, mask=mask_m, other=0.0)

    mish0 = x0 * tl.sigmoid(x0)
    mish1 = x1 * tl.sigmoid(x1)

    out = 0.5 * (mish0 + mish1)

    tl.store(Y + offs_m * sy0 + pid_n * sy1, out, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C = x.shape
        out = torch.empty((N, C // 2), dtype=x.dtype, device=x.device)

        sx0, sx1 = x.stride()
        sy0, sy1 = out.stride()

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE), C // 2)
        _mish_avgpool1d_kernel[grid](x, out, N, C, sx0, sx1, sy0, sy1,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
