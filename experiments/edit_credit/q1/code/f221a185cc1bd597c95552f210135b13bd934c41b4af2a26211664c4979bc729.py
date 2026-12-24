import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, N, exponent, scale, inv_scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # integer power via repeated squaring
    res = tl.where(mask, 1.0, 0.0).to(x.dtype)
    base = x
    e = exponent
    while e > 0:
        if (e & 1) == 1:
            res = res * base
        base = base * base
        e = e >> 1
    y = res
    # torch.round(x, decimals=d) == round-half-to-even(x * 10^d) / 10^d
    scaled = y * scale
    r = tl.floor(scaled + 0.5)
    frac = scaled - tl.floor(scaled)
    is_half = (frac == 0.5)
    fl = tl.floor(scaled)
    fi = fl.to(tl.int64)
    fl_even_b = (fi & 1) == 0
    r = tl.where(is_half, tl.where(fl_even_b, fl, fl + 1.0), r)
    out = r * inv_scale
    tl.store(out_ptr + offs, out, mask=mask)


def _compute_scale(decimals):
    return float(10 ** decimals)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        exponent = int(self.power_exponent)
        scale = _compute_scale(int(self.round_decimals))
        inv_scale = 1.0 / scale
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_round_kernel[grid](x, out, N, exponent, scale, inv_scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
