import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(
    x_ptr, out_ptr, N, BS: tl.constexpr,
):
    # Fused elementwise replication of the reference chain, computed in fp32:
    #   mish  = x * softplus(x)
    #   out   = F.hardsigmoid(mish / 2) = clamp(mish/2 + 0.5, 0, 1)
    #
    # F.mish computes x * softplus(x) = x * log1p(exp(x)).  log1p(exp(x)) is
    # formed as log(exp(x) + 1) so that the two fp32 elementwise ops (exp, then
    # log) are each individually rounded exactly as torch does, giving the same
    # fp32 mish as the reference before the /2 and hardsigmoid are applied.
    #
    # Each program owns one disjoint, contiguous [BS] tile of the flattened [N]
    # tensor; every element is read once and written exactly once.
    start = tl.program_id(0) * BS
    offs = start + tl.arange(0, BS)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    ex = tl.exp(x)
    sp = tl.log(ex + 1.0)              # log1p(exp(x)) = softplus(x)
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
        BS = 1024
        _mish_hardsigmoid_kernel[(triton.cdiv(N, BS),)](x, out, N, BS=BS)
        return out
