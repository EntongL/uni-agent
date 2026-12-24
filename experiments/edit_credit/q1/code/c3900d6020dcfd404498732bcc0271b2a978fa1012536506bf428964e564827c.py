import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_trunc_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # softplus(x) = log(1 + exp(x))
        sp = tl.log(1.0 + tl.exp(x))
        # tanh(sp) = 2 * sigmoid(2*sp) - 1
        sp2 = 2.0 * sp
        tanh_sp = 2.0 / (1.0 + tl.exp(-sp2)) - 1.0
        mish = x * tanh_sp
        # trunc toward zero: x - fmod(x, 1)
        y = mish - tl.fmod(mish, 1.0)
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _mish_trunc_kernel[grid](x, y, n_elements, BLOCK=BLOCK, num_warps=4)
        return y
