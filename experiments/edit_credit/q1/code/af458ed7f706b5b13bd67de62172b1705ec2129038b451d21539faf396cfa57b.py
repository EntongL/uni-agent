import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Y,
                 N,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sig = tl.sigmoid(x)
    mish = x * sig
    tl.store(Y + offs, mish, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = B * C * H
        out = torch.empty((B, C, H), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
