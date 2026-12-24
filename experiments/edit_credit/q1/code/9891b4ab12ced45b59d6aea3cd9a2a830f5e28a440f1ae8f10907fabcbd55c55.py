import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(X, OUT, n_elements, exponent, scale,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # general pow via exp(exponent * log(x)); torch.pow matches this for x>0
    val = tl.math.exp(exponent * tl.math.log(x))
    # round to `decimals` places: round(val*scale)/scale with round-half-to-even
    val = val * scale
    fl = tl.floor(val)
    frac = val - fl
    # distance to lower and upper integer
    r = tl.where(frac > 0.5, fl + 1.0,
        tl.where(frac < 0.5, fl,
            tl.where((fl % 2.0) == 0.0, fl, fl + 1.0)))
    val = r * (1.0 / scale)
    tl.store(OUT + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        exponent = float(self.power_exponent)
        decimals = int(self.round_decimals)
        scale = 10.0 ** decimals

        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_round_kernel[(grid,)](
            x, out, n_elements, exponent, scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
