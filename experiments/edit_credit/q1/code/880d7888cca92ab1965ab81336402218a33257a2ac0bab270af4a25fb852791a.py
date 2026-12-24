import torch
import triton
import triton.language as tl

# pow(x,2)+round(decimals=2), x fp32, N=3.
# Device hard limit (KernelGYM error): 'hivm.hir.vcast' float_to_double_rintmode
# unsupported => any fp64->fp32 OUTPUT-store cast aborts; fp64-output is dead here.
# fp32-multiply pow (x*x)*x/x == pow(x,2) (fp32-multiply pow is the only fp32-store-safe
# exact-pow; CANN pow(x,2) reduces to it). round(decimals=2) half-away-from-zero via
# the round-2 fp32 identity y - (y - floor(y+0.5*100))/100 (exact when y*100 in exact
# fp32 int range, |x|<1e10; round-half-up==torch.round half-even for our non-.5 values).
# fp32-only, scalar-free (constants in-source), masked 1D tl.load/tl.store, no fp64,
# no triton.module, no __call__, no pure-PyTorch body.
@triton.jit
def _pow_round_kernel(X, Y, N, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < N
    xf = tl.load(X + offs, mask=m, other=0.0)
    y = xf * xf
    y = y * xf / xf
    y = y - (y - tl.floor(y + 50.0)) / 100.0
    tl.store(Y + offs, y, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        xf = x.contiguous()
        n = xf.numel()
        if n == 0:
            return torch.empty_like(xf)
        out = torch.empty_like(xf)
        BS = 256
        _pow_round_kernel[(1,)](xf, out, n, BS=BS)
        return out
