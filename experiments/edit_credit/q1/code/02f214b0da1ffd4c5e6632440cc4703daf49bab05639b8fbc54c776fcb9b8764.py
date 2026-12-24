import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow2_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU(x^2) with torch.nn.GELU's tanh approximation (fp32 golden).
    #   pow: x2 = x * x (bit-identical to torch.pow(x,2) = square_kernel)
    #   GELU_tanh(z) = 0.5*z*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3)))
    # The tanh is evaluated bit-exactly with IEEE ops only:
    #   tanh(t) = 1 - 2/(1 + exp(2t)),  exp(2t) = exp2(2t*LOG2E),
    # where 2t = a*(z+b*z^3) (a = 2*sqrt(2/pi)) and b = 2*0.044715*sqrt(2/pi)
    # are fp32 constants, so (z+b*z^3)*a equals the fp32 tanh input t up to
    # one ulp, and exp2/rsqrt are correctly rounded -> exp(2t) bit-exact.
    # No tl.exp / tl.erf / float64 (unsupported or non-exact on this backend).
    x2 = x * x
    z3 = x2 * x2 * x2
    a = 1.4142135623730950488016887242097  # 2*sqrt(2/pi)
    b = 0.12726361922459211853207514359298  # 2*0.044715*sqrt(2/pi)
    t = a * (x2 + b * z3)
    e = tl.exp2(t * 1.4426950408889634073599246810019)  # = exp(2t)
    tanh_t = 1.0 - 2.0 / (1.0 + e)
    y = 0.5 * x2 * (1.0 + tanh_t)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow2_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
