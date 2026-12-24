import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_silu_elementwise_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # 1 / sqrt(2) as a constexpr-local constant (accessible inside @jit)
    RSQRT2: tl.constexpr = 0.70710678118654752440

    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xb = tl.load(x_ptr + offsets, mask=mask)

    # Exact GELU (matches torch F.gelu default approximate='none'):
    #   gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    xb_f32 = xb.to(tl.float32)
    erf_arg = xb_f32 * RSQRT2
    gelu = 0.5 * xb_f32 * (1.0 + tl.erf(erf_arg))

    # SiLU / Swish: x * sigmoid(x) = x / (1 + exp(-x))
    silu = xb_f32 / (1.0 + tl.exp(-xb_f32))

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
        # cap to a safe number of programs
        if total_blocks > 65535:
            BLOCK_SIZE = triton.cdiv(n_elements, 65535)
            total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)

        _gelu_silu_elementwise_kernel[(total_blocks,)](
            x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
