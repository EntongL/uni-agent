import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_pow_kernel(x_ptr, param_ptr, out_ptr, n_elements, exponent, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        p = tl.load(param_ptr + offs, mask=mask)
        result = tl.math.exp2(tl.log2(tl.abs(x + p)) * exponent)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent):
        super().__init__()
        self.input_tensor = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _abs_pow_kernel[grid](
            x, self.input_tensor, out, n_elements, self.exponent,
            BLOCK=BLOCK,
        )
        return out
