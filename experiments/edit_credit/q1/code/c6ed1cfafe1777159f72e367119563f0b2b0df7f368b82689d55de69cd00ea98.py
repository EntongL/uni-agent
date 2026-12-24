import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_trunc_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # softplus(x) = log(1 + exp(x)), numerically stable
        softplus = tl.log(1.0 + tl.exp(x))
        # tanh(z) = 2 / (1 + exp(-2z)) - 1
        tanh_z = 2.0 / (1.0 + tl.exp(-2.0 * softplus)) - 1.0
        y = x * tanh_z
        # trunc: toward zero
        y_trunc = tl.where(y >= 0, tl.floor(y), tl.ceil(y))
        tl.store(out_ptr + offs, y_trunc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _mish_trunc_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
