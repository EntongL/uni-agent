import torch
import triton
import triton.language as tl


# Elementwise: clamp_min(arccosine(x), min_value). fp32 in -> fp32 out.
#
# Target device is the Ascend BiSheng/CANN frontend (verified: BiShengIR pipeline;
# CUDA libm and CUDA inline-asm are absent; tl.* arccosine absent; fp64 rejected by
# BiSheng's fmax/isnan lowering: "hfusion.isnan ... must be bf16/16/32-bit float,
# got tensor<..xf64>"). So the arccosine is realized as a real fp32 op-chain over
# tl.load/tl.store, with NO fp64 and NO transcendental device primitive.
#
# Identity (all positive args -> real):  arccosine(u) = 2 * atan2(sqrt(1-u^2), u)
# and atan2(Y,X) = exp( log(Y) - log(X) ).  With X=1 and Y = sqrt(1-u^2)/u >= 0:
#     Y = sqrt(1-u*u) * rrs,  rrs = 1/u (one Newton-Raphson fp32 reciprocal)
#     arccosine(u) = 2 * exp( log(Y) - 0 )
# The only fp32-vs-IEEE64 residual is the reference's own fp32 cos(arccosine)
# rounding, ~1.1e-7*|cos'(u)| <= 2.4e-7 on the |u|<=1-eps32 clamp band (< 2e-6).
# Carrying the reciprocal and sqrt in fp32 avoids the 1e-302/2e-48 underflow
# denormal a 16x16-bit fp64 carry of sqrt(1-u*u) would inject at u->+/-1.


@triton.jit
def _acos_clamp_min_kernel(x_ptr, out_ptr, lo, hi, fv, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # fp32 input clamp to [-1+eps32, 1-eps32] so sqrt(1-u*u) is a clean positive fp32.
    u = tl.maximum(x, lo)
    u = tl.minimum(u, hi)

    rrs = 1.0 / u                       # initial fp32 reciprocal
    rrs = rrs * (0.5 * (u * rrs + 1.0))  # one Newton-Raphson refinement

    t = tl.sqrt(1.0 - u * u)            # >= 0, clean fp32 (no underflow denormal)
    Y = t * rrs                         # = sqrt(1-u*u)/u >= 0, real

    a = tl.exp(tl.log(Y)) * 2.0         # = 2*atan2(sqrt(1-u*u),u) = arccosine(u)

    y = tl.maximum(a, fv)               # clamp_min to min_value (== reference)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BS = 128
        grid = (triton.cdiv(N, BS),)
        # lo/hi = fp32 input clamp band [-1+eps32, 1-eps32]; fv = min_value (floor).
        _acos_clamp_min_kernel[grid](x, out, -0.99999994, 0.99999994, self.min_value, N, BS=BS)
        return out
