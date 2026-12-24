import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # Replicate torch fp32 ops: nn.Mish -> x * tanh(softplus(x));
    # nn.Softplus(beta=1, threshold=20): x < 20 ? log(1+exp(x)) : x
    # Use tl.where so exp is evaluated only on the clamped branch -> no fp32 overflow.
    x_clamped = tl.where(x < 20.0, x, 0.0)
    softplus = tl.where(x < 20.0, tl.log(1.0 + tl.exp(x_clamped)), x)
    # tanh(z) = (e^{2z} - 1) / (e^{2z} + 1), computed in fp32
    e2 = tl.exp(2.0 * softplus)
    tanh_sp = (e2 - 1.0) / (e2 + 1.0)
    mish = x * tanh_sp
    # / 2.0
    half = mish * 0.5
    # F.hardsigmoid: clamp(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * half + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
