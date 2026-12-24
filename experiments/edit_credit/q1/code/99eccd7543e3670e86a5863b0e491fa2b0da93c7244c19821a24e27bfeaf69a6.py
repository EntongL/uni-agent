import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_exp_kernel(inp_ptr, out_ptr, exponent, base, N, IS_INT_EXP: tl.constexpr, INT_EXP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(inp_ptr + offsets, mask=mask)
    if IS_INT_EXP:
        if INT_EXP == 0:
            xp = tl.full_like(x, 1.0)
        elif INT_EXP == 1:
            xp = x
        elif INT_EXP == 2:
            xp = x * x
        elif INT_EXP == 3:
            xp = x * x * x
        elif INT_EXP == 2 * 2:
            x2 = x * x
            xp = x2 * x2
        else:
            xp = tl.math.pow(tl.abs(x), INT_EXP.to(tl.float32)) * tl.where(x < 0, -1.0, 1.0)
    else:
        xp = tl.math.pow(x, exponent)
    res = tl.math.exp(xp * base)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base

    def forward(self, x):
        inp = self.input_data
        N = inp.numel()
        inp_c = inp.contiguous()
        out = torch.empty_like(inp_c)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        expv = self.exponent
        fe = float(expv)
        is_int = fe.is_integer() and 0 <= fe <= 4
        if is_int:
            ie = int(expv)
            _pow_exp_kernel[grid](inp_c, out, fe, float(self.base), N,
                                  IS_INT_EXP=True, INT_EXP=ie, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _pow_exp_kernel[grid](inp_c, out, fe, float(self.base), N,
                                  IS_INT_EXP=False, INT_EXP=0, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.tensor([1.0])]


def get_init_inputs():
    return [10, 2, 0.5]
