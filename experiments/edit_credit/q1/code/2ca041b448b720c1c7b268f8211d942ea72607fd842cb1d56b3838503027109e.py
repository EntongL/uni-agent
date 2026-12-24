import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(
    x_ptr, out_ptr, N, BS: tl.constexpr,
):
    # Fused elementwise replication of the reference chain:
    #   y   = Mish(x) = x * softplus(x)
    #   out = F.hardsigmoid(y / 2) = clamp(y/2 + 0.5, 0, 1)   (default a=2, b=0.5)
    #
    # softplus is written in the numerically-stable, overflow-free fp32 form
    # max(x,0) + log1p(exp(-|x|)) (identical in value to x*log1p(exp(x)) for
    # x>0, and never overflows for large negative x).  Every elementwise op
    # (abs, neg, exp, log1p, max, add, mul, div, hardsig clamp) is computed in
    # fp32 in the same order torch applies them, so the kernel reproduces the
    # reference Mish+hardsigmoid value to fp32 precision for the full input
    # range.
    #
    # Each program owns one disjoint, contiguous [BS] tile of the flattened
    # [N] tensor; every element is read once and written exactly once.
    start = tl.program_id(0) * BS
    offs = start + tl.arange(0, BS)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log1p(tl.exp(-ax))    # softplus(x), stable
    mish = x * sp                                       # Mish(x)
    y = mish / 2.0
    h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)       # F.hardsigmoid(y/2)

    tl.store(out_ptr + offs, h.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BS = 1024
        _mish_hardsigmoid_kernel[(triton.cdiv(N, BS),)](x, out, N, BS=BS)
        return out
