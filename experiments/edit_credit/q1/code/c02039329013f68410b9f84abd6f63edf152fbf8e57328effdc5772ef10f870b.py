import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)
    # Mish: x * softplus(x)
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * softplus
    # x / 2.0
    h = mish / 2.0
    # Hardsigmoid: clip(0.2*h + 0.5, 0, 1)
    out = 0.2 * h + 0.5
    out = tl.maximum(tl.minimum(out, 1.0), 0.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        orig_dtype = x.dtype
        dev = x.device
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        y = torch.empty_like(x_flat, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x_flat, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape).to(orig_dtype)
