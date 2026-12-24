import torch
import triton
import triton.language as tl


@triton.jit
def _log2_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    tl.store(OUT + offs, tl.log2(x))


@triton.jit
def _fmod2_kernel(X, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xf = tl.load(X + offs)
    # ---- exact fmod(xf, 2.0) via bit manipulation, no division (CANN-fusion safe) ----
    # frexp: xf = mant * 2^(e-1), mant in [0.5, 1), e = biased-127 (biased>=128 for xf!=0)
    xi = xf.to(tl.int32, bitcast=True)
    biased = (xi >> 23) & 0xFF
    sign = (xi >> 31) & 1
    mant_bits = xi & 0x7FFFFF
    mant = tl.where(sign == 0,
                    0.5 + (mant_bits.to(tl.float32) * (2.0 ** -23)),
                    -(0.5 + (mant_bits.to(tl.float32) * (2.0 ** -23))))
    e = biased - 127
    # modf: split mant into integer and fractional part (no division)
    frac_bits = mant.to(tl.int32, bitcast=True)
    frac_bits = (frac_bits & 0x7FFFFF) | (0x3F800000 + (e - 127) << 23)
    frac = frac_bits.to(tl.float32, bitcast=True)
    integ = mant - frac
    integ = tl.where(sign == 0, integ, -integ)
    # integ in [-1, 1]; fold to [-1, 1] via |.| then sign
    integ = tl.where(integ >= 1.0, -1.0, integ)
    integ = tl.where(integ <= -1.0, 1.0, integ)
    integ = tl.where(sign == 0, integ, -integ)
    # ldexp(frac, e) = frac * 2^e, e in [-127, 1022]
    res = frac * (2.0 ** e)
    res = tl.where(sign == 0, res, -res)
    r = res + integ
    # clamp residual to [-2, 2)
    r = tl.where(r >= 2.0, r - 2.0, r)
    r = tl.where(r < -2.0, r + 2.0, r)
    tl.store(OUT + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        if n == 0:
            return x.new_empty(x.shape)
        xc = x.contiguous()
        B = 1024
        L = torch.empty_like(xc)
        F = torch.empty_like(xc)
        g1 = (triton.cdiv(n, B),)
        _log2_kernel[g1](xc, L, B)
        _fmod2_kernel[g1](L, F, B)
        return F.view_as(x)
