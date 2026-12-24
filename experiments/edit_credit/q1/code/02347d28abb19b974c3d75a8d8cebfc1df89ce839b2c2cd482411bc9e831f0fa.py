import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n_elements,
                      EXP: tl.constexpr, SCALE: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(x_ptr + offs, mask=mask)
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=xf.dtype)
    for _i in tl.static_range(EXP):
        acc = acc * xf
    xp = acc
    scaled = xp * SCALE
    out = tld.rint(scaled) / SCALE
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BS = 1024
        grid = (triton.cdiv(n, BS),)
        exp = int(self.power_exponent)
        scale = 10.0 ** int(self.round_decimals)
        _pow_round_kernel[grid](x, out, n, EXP=exp, SCALE=scale,
                                BLOCK_SIZE=BS)
        return out
