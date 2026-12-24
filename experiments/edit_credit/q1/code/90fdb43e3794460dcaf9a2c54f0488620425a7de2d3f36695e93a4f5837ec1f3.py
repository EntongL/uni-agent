import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Fused elementwise op matching the reference exactly:
    #   mish   = x * softplus(x) = x * log(1 + exp(x))
    #   y      = mish / 2
    #   out    = F.hardsigmoid(y) = clamp(y + 0.5, 0, 1)   (default a=2, b=0.5)
    #
    # Each program owns one disjoint, contiguous [BLOCK_SIZE] tile of the
    # flattened [N] tensor; every element is read once and written exactly
    # once, so no element is ever left stale or overwritten.
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    ex = tl.exp(x)
    sp = tl.log(ex + 1.0)          # softplus(x) = log(1 + exp(x))
    mish = x * sp
    y = mish / 2.0
    h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)   # hardsigmoid

    tl.store(out_ptr + offs, h.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](
            x, out, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
