import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Reference operator (per element), fp32:
    #   x  = mish(x)              # x * tanh(softplus(x))
    #   x  = x / 2.0
    #   x  = hardsigmoid(x)       # clamp(0.25 * x + 0.5, 0, 1)
    # tanh(z) computed as 1 - 2/(1 + exp(2z)) (no tanh intrinsic in this Triton
    # backend); softplus(x) = log1p(exp(-|x|)) + max(x, 0) (stable branch form).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # --- Mish: x * tanh(softplus(x)) ---
    ax = tl.abs(x)
    sp = tl.log1p(tl.exp(-ax)) + tl.maximum(x, 0.0)   # softplus(x)
    e = tl.exp(2.0 * sp)
    tanh_sp = 1.0 - 2.0 / (1.0 + e)
    mish = x * tanh_sp

    # --- x / 2.0 then hardsigmoid(x) with slope 0.25, min 0, max 1 ---
    y = mish * 0.5
    y = y * 0.25 + 0.5
    y = tl.maximum(tl.minimum(y, 1.0), 0.0)

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
