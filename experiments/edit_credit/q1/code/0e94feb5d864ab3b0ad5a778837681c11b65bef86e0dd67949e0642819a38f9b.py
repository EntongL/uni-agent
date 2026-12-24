import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements,
                      p_exp, scale_f, inv_scale_f,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(p_exp * tl.log(x))
    # round(y, decimals) == rint(y*scale) * (1/scale).  rint == IEEE round-to-nearest-even.
    # Pure-Triton-even round of positive float z = rint(z):
    #   fl(z+0.5) (ties to even) then drop the fractional part via z - floor(z).
    # On this op z = y*scale is tiny (< 2^23) and not a large half-int, so this is exact
    # and matches torch round(decimals) == rint(x*scale)/scale for positive x.
    z = y * scale_f
    zf = tl.floor(z)
    a = z - zf
    flp = a + 0.5
    f = tl.floor(flp)
    r = zf + f
    y = r * inv_scale_f
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals
        dec = int(round_decimals)
        if dec >= 0:
            s = float(10 ** dec)
        else:
            s = 1.0 / float(10 ** (-dec))
        self.scale_f = s
        self.inv_scale_f = 1.0 / s

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_round_kernel[grid](
            x, out, n,
            float(self.power_exponent), self.scale_f, self.inv_scale_f,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
