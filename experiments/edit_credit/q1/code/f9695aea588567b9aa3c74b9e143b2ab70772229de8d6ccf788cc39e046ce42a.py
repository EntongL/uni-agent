import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_silu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xf = tl.floor(x)
    # silu(xf) = xf * sigmoid(xf) = xf / (1 + exp(-xf))
    out = xf * tl.sigmoid(xf)
    tl.store(Y + offs, out, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = _next_pow2(max(1, N))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _floor_silu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
