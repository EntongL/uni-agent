import torch
import torch.nn as nn
import triton
import triton.language as tl


# One-pass fused elementwise Triton kernel for the reference Softplus + min/scale chain.
#
#   sp  = log1p(exp(x))                 # Softplus, beta = 1, threshold = 20
#   out = 2 * min(sp, 1.0)              # reference: min(sp,1.0) -> *0.5 -> min(_,1.0) -> *2.0
#                                       #   the middle min(*0.5, 1.0) is a no-op (value <= 0.5)
#
# Softplus is computed in fp64 so it is numerically exact, then cast back to fp32 to match
# the reference dtype (the reference returns float32). log1p/exp/log/exp2/log2 are all
# fp64 libdevice calls, so tl.log1p(tl.exp(x)) reproduces torch's own Softplus bit-for-bit;
# the fp64 intermediates avoid the expm1/log1p-underflow and exp-underflow/overflow corner
# cases that plague the naive fp32 form.
@triton.jit
def _softplus_min_scale_kernel(Xp, Op, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(Xp + offs, mask=mask)
    xf = x.to(tl.float64)
    sp = tl.log1p(tl.exp(xf))
    sp32 = sp.to(tl.float32)
    y = tl.minimum(sp32, 1.0) * 2.0
    tl.store(Op + offs, y, mask=mask)


def _softplus_min_scale(x):
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _softplus_min_scale_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        return _softplus_min_scale(x)
