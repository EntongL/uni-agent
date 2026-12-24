import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    inf = tl.abs(x) == float("inf")
    y = tl.where(inf, 1.0, 0.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        y = torch.empty_like(x_flat, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isinf_relu_kernel[grid](x_flat, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
