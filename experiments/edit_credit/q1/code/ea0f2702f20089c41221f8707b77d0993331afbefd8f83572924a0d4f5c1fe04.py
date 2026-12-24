import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)

    # --- GELU (exact): 0.5 * x * (1 + erf(x / sqrt(2))) ---
    # erf approximated by Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7).
    sqrt2_r = 0.70710678118654752440  # 1/sqrt(2)
    zx = x * sqrt2_r
    azx = tl.abs(zx)
    signx = tl.where(zx < 0, -1.0, 1.0)

    tt = 1.0 / (1.0 + 0.3275911 * azx)
    p1 = 1.061405429 * tt - 1.453152027
    p2 = p1 * tt + 1.421413741
    p3 = p2 * tt - 0.284496336
    p4 = p3 * tt + 0.254829592
    poly = p4 * tt
    exp_term = tl.exp(-(azx * azx))
    y = 1.0 - poly * exp_term
    erf_zx = signx * y

    gelu = 0.5 * x * (1.0 + erf_zx)

    # --- SiLU: x * sigmoid(x) = x / (1 + exp(-x)) ---
    silu = x / (1.0 + tl.exp(-x))

    out = gelu + silu
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
