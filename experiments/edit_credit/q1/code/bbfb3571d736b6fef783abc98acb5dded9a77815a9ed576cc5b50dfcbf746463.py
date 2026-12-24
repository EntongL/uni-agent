import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_pow_kernel(x_ptr, param_ptr, out_ptr, n_elements, exponent, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for tile in range(pid, n_elements, num_progs * BLOCK):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        p = tl.load(param_ptr + offs, mask=mask)
        base = tl.abs(x + p)
        result = tl.exp(exponent * tl.log(base))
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
            x, self.input_tensor, out, n_elements, self.exponent, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
