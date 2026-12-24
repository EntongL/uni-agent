import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(
    x_ptr,
    out_ptr,
    n,
    power_exponent,
    factor,
    inv_factor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    p = tl.pow(xf, power_exponent).to(tl.float32)
    pf = p.to(tl.float64)
    scaled = pf * factor
    rounded = tl.floor(scaled + 0.5)
    r64 = (rounded * inv_factor).to(tl.float32)
    tl.store(out_ptr + offs, r64, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        p32 = float(self.power_exponent)
        rd = float(self.round_decimals)
        f_int = int(rd)
        f_frac = abs(rd - float(f_int))
        s10 = 10 ** f_int
        if f_frac < 1e-9:
            if f_int >= 0:
                factor = float(s10)
            else:
                factor = 1.0 / float(10 ** (-f_int))
            factor_exact = True
        else:
            factor = 10 ** rd
            factor_exact = False
        inv_factor = 1.0 / factor
        out = torch.empty_like(x)
        x32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        n = x.numel()
        xflat = x32.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_round_kernel[grid](
            xflat,
            oflat,
            n,
            p32,
            factor,
            inv_factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
