import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, H, W, TPB: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Elementwise: Y_flat[i] = X_flat[i] if (i % W) >= ((i // W) % H) else 0
    # Each program handles TPB consecutive flat elements.
    pid = tl.program_id(0)
    base = pid * TPB
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < TPB
    i = base + offs
    w = i % W
    h = (i // W) % H
    keep = (w >= h) & m
    vals = tl.load(X + i, mask=m)
    vals = tl.where(keep, vals, 0.0)
    tl.store(Y + i, vals, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        y = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        total = B * H * W
        TPB = 2  # elements per program -> total/2 programs, keeps coreDim <= 65535
        BLOCK_SIZE = triton.next_power_of_2(TPB)
        nprog = total // TPB
        _triu_reshape_kernel[(nprog,)](x, y, H, W, TPB=TPB, BLOCK_SIZE=BLOCK_SIZE)
        return y
