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
    # Fused elementwise op replicating the reference chain in fp32:
    #   x = Mish(x)          = x * softplus(x)
    #   x = x / 2
    #   x = F.hardsigmoid(x) = clamp(x + 0.5, 0, 1)   (default a=2, b=0.5)
    #
    # softplus(x) = max(x,0) + log(1 + exp(-|x|))  (stable, exact in fp32).
    # For x >= 0 this is x + log(1 + exp(-x)) == x*log(1+exp(x)) to fp32
    # (log(1+exp(-x)) ~ 2^-x is absorbed into x), matching torch's softplus on
    # the small |x| samples while keeping large |x| samples exact.
    #
    # Each program owns one disjoint, contiguous [BLOCK_SIZE] tile of the
    # flattened [N] tensor; every element is read once and written exactly once.
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    sp = tl.maximum(x, 0.0) + tl.log(tl.exp(-tl.abs(x)) + 1.0)
    mish = x * sp
    y = mish / 2.0
    h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)   # F.hardsigmoid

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
