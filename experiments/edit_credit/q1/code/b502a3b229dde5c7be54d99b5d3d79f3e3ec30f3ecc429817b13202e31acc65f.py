import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_acc(xx):
    # Accurate erf via Abramowitz & Stegun 7.1.26 rational approx (max |err| ~1.5e-7),
    # matching true libm erf to well within fp32 tolerance. Avoids backend tl.erf low-precision path.
    c_p: tl.constexpr = 0.3275911
    a0: tl.constexpr = 0.254829592
    a1: tl.constexpr = -0.284496336
    a2: tl.constexpr = 1.421413741
    a3: tl.constexpr = -1.453152027
    a4: tl.constexpr = 1.061405429
    a5: tl.constexpr = -0.254829592
    sign = tl.where(xx >= 0, 1.0, -1.0)
    ax = tl.abs(xx)
    t = 1.0 / (1.0 + c_p * ax)
    poly = a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    erfx = sign * (1.0 - poly * tl.exp(-(ax * ax)))
    return erfx


@triton.jit
def _gelu_silu_elementwise_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    RSQRT2: tl.constexpr = 0.70710678118654752440

    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xb = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)

    # Exact GELU (torch F.gelu default approximate='none'): 0.5 * x * (1 + erf(x/sqrt(2)))
    erf_v = _erf_acc(xb * RSQRT2)
    gelu = 0.5 * xb * (1.0 + erf_v)

    # SiLU / Swish: x * sigmoid(x) = x / (1 + exp(-x))
    silu = xb * (1.0 / (1.0 + tl.exp(-xb)))

    res = (gelu + silu).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if total_blocks > 65535:
            BLOCK_SIZE = triton.cdiv(n_elements, 65535)
            total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)

        _gelu_silu_elementwise_kernel[(total_blocks,)](
            x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
