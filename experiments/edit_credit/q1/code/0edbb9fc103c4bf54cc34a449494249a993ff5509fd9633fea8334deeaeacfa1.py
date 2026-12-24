import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_half_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # ---- Probe: device Mish via log1p/exp composition, canonical op order ----
    # softplus(x) = log1p(exp(-|x|)) + max(x,0)   (log1p/exp form, NOT tanh)
    softplus = tl.log1p(tl.exp(-tl.abs(x))) + tl.maximum(x, 0.0)
    # mish = x * tanh(softplus); tanh(z) = 1 - 2/(1+exp(2z))
    tanh_sp = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * softplus))
    mish = x * tanh_sp

    # hardsigmoid(mish/2) with slope 0.25, min 0, max 1 (canonical order)
    y = mish / 2.0
    y = y + 0.5
    y = y * 0.25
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
        _mish_half_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
