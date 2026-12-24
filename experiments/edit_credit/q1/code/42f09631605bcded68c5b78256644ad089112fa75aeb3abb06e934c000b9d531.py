import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out,
                           S, L2,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * S
    o = Out + pid * L2

    offs = tl.arange(0, BLOCK_SIZE)
    for off in range(0, L2, BLOCK_SIZE):
        pos = 2 * off + offs
        p0 = pos * 2
        p1 = pos * 2 + 1

        x0 = tl.load(base + p0)
        x1 = tl.load(base + p1)

        sig0 = 1.0 / (1.0 + tl.exp(-x0))
        sig1 = 1.0 / (1.0 + tl.exp(-x1))

        t0 = x0 * sig0
        t1 = x1 * sig1

        y = (t0 + t1) * 0.5
        tl.store(o + off + offs, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        L2 = L // 2
        x = x.contiguous()
        out = torch.empty((B, L2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        _mish_avgpool1d_kernel[(B,)](x, out, L, L2, BLOCK_SIZE=BLOCK_SIZE)
        return out
