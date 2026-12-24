import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_neg_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.maximum(-x, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat)
        N = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_neg_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
