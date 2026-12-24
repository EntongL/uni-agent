import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(X, Y, exponent, scale, inv_scale, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    p = tl.math.pow(x, exponent)
    r = tl.math.round(p * scale)
    y = r * inv_scale
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        scale = float(10) ** self.round_decimals
        inv_scale = 1.0 / scale
        exponent = float(self.power_exponent)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_round_kernel[grid](x, y, exponent, scale, inv_scale, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
