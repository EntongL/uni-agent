import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, M, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = pid_m * M
    out_off = pid_m * (M // 2)
    n_mask = offs_n < (M // 2)

    x0 = tl.load(X + base + 2 * offs_n, mask=n_mask, other=0.0)
    x1 = tl.load(X + base + 2 * offs_n + 1, mask=n_mask, other=0.0)

    # Replicate torch's sigmoid exactly: reciprocal 1 / (1 + exp(-x)),
    # where the division is done by multiplying by the reciprocal of (1+exp(-x)).
    e0 = tl.exp(-x0)
    e1 = tl.exp(-x1)
    r0 = 1.0 / (1.0 + e0)
    r1 = 1.0 / (1.0 + e1)
    m0 = x0 * r0
    m1 = x1 * r1

    y = (m0 + m1) * 0.5
    tl.store(Out + out_off + offs_n, y, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        B, M = x.shape
        out = torch.empty((B, M // 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(M // 2, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
