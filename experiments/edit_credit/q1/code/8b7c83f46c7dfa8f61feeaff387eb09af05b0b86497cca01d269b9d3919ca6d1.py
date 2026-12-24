import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements,
                      p_exp, scale_f,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(p_exp * tl.log(x))
    # round(y, decimals) == round(y*scale)/scale; round() == rint (banker's rounding)
    y = tl.math.rint(y * scale_f) * (1.0 / scale_f)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals
        # decimals <= 0 : scale = 10**decimals in [0.1,1); decimals > 0 : scale = 1/10**decimals
        dec = int(round_decimals)
        self.scale_f = float(10 ** dec) if dec <= 0 else float(1.0 / (10 ** dec))

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_round_kernel[grid](
            x, out, n,
            float(self.power_exponent), self.scale_f,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
