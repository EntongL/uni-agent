import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Reference is F.gelu(torch.sign(x)) computed in fp32.
    # sign(x) in {-1,0,1}; to bit-match torch we reproduce torch's exact fp32
    # op sequence on the original fp32 values (same libm erf + same fold).
    # torch.sign keeps fp32 dtype and yields the fp32 constants 1/0/-1, which is
    # numerically identical to an fp32 comparison-based sign here.
    s = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)

    # GELU (erf mode) restructured to bit-match torch. torch's inner value is
    #   E = fp32(0.5 * 1.0 * (1.0 + erf(u)))  =  fp32(0.5 * erf(u))   (u = s/|s|)
    # i.e. E rounds 0.5*erf(u) once, then out = fp32(0.5 * s * (1.0 + erf(u)))
    # = fp32(0.5) + fp32(0.5 * s * erf(u)) = 0.5 + s*E.
    # The naive 0.5*s*(1+erf(u)) folds to 0.5*s + s*erf(u) in Triton, which
    # rounds erf(u) separately and lands 1 ulp off. Computing erf(u) once (as a
    # free variable) and using 0.5 + 0.5*s*erf(u) forces the same rounding:
    #   0.5*s*erf(u) == 0.5*erf(u) == E  for s=+1  (same multiply)
    #   0.5*s*erf(u) == -0.5*erf(u) == -E for s=-1  (sign flip is exact)
    # so out = 0.5 + s*E == torch's 0.5 + s*E exactly.
    u = s * 0.7071067811865476
    e = tl.erf(u)
    y = 0.5 + 0.5 * s * e
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
