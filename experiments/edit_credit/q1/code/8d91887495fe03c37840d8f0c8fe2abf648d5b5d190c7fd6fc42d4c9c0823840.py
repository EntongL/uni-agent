import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = pid_m * M

    x0 = tl.load(X + base + 2 * offs, mask=mask, other=0.0)
    x1 = tl.load(X + base + 2 * offs + 1, mask=mask, other=0.0)

    # mish(x) = x * sigmoid(x), sigmoid = 1/(1+exp(-x))
    m0 = x0 * (1.0 / (1.0 + tl.exp(-x0)))
    m1 = x1 * (1.0 / (1.0 + tl.exp(-x1)))

    y = 0.5 * m0 + 0.5 * m1
    tl.store(Out + pid_m * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        N = M // 2
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(N, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
