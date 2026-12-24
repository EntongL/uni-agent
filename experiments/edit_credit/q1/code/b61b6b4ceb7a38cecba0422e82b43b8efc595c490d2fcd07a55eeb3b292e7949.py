import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, N, exponent, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    xp = tl.exp(exponent * tl.log(x))
    r = xp * scale + 0.5
    r = tl.where(xp >= 0, r, -r)
    val = tl.floor(r) / scale
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        exponent = float(self.power_exponent)
        d = int(self.round_decimals)
        scale = float(10 ** d) if d > 0 else 1.0
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_round_kernel[grid](x, out, N, exponent, scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
