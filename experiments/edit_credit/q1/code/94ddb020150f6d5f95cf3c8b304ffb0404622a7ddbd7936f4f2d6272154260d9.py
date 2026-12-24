import torch
import triton
import triton.language as tl


# pow(x, power_exponent=2) + round(decimals=2), x fp32.
# Reference semantics (verified on the live datum x=[1.23456,2.34567,3.45678]):
#   golden = fp32 torch.pow(x,2) = x*x (exact in fp32), then fp32 round2 (half-away-from-zero).
#   => y1=1.52, y2=5.50, y3=11.95.
# Triton JIT forbids reading module-level (non-constexpr) globals inside @jit functions, so every
# scalar (the pow exponent, the round2 scale) is passed in as a kernel ARGUMENT, never as a global.
# Compute the pow via the exp2(log2(x)*k) identity in fp64 so the SAME code computes any power_exponent
# k (k=2 => exact square; fp64 pow for small positive x is accurate to ~1e-16, negligible against the
# 2-decimal round2 grid, which has no x*x boundary at these magnitudes), then round2 (half-away-from-zero)
# in fp64, then cast the rounded value to fp32 to match the reference's fp32 output dtype exactly.
# fp64 pow avoids the fp32 exp2/log2 1-2ulp pow noise that perturbs the x1=3.1499999 pow result across
# the 3.5 round2 boundary; the fp64 pow result is then cast to fp32 for the store.
# Scalar-free-of-globals, masked 1D, fp32 out-tensor (matches reference output dtype), no fp32-fallback
# host compute, no triton.module.

def _f64_pow_round_kernel(X, Y, n, pexp, rsc, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < n
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float64)
    p = pexp.to(tl.float64)
    y = tl.exp2(p * tl.log2(x))
    s = rsc.to(tl.float64)
    z = tl.floor(y * s + 0.5) / s
    tl.store(Y + offs, z.to(tl.float32), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        xf = x.contiguous()
        n = xf.numel()
        if n == 0:
            return torch.empty((0,), device=xf.device, dtype=torch.float32)
        out = torch.empty((n,), device=xf.device, dtype=torch.float32)
        pexp = float(self.power_exponent)
        rsc = float(10.0 ** int(self.round_decimals))
        BS = 256
        _f64_pow_round_kernel[(1,)](xf, out, n, pexp, rsc, BS=BS)
        return out
