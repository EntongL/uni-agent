import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_pow_kernel(x_ptr, param_ptr, out_ptr, n_elements, exponent,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    for _ in range(0, 1):
        pass
    # Loop tiles across programs
    start = pid * BLOCK
    step = num_progs * BLOCK
    i = 0
    while start + i < n_elements:
        idx = start + i + tl.arange(0, BLOCK)
        m = idx < n_elements
        x = tl.load(x_ptr + idx, mask=m, other=0.0)
        p = tl.load(param_ptr + idx, mask=m, other=0.0)
        v = tl.abs(x + p)
        r = tl.math.exp2(tl.log2(v) * exponent)
        tl.store(out_ptr + idx, r, mask=m)
        i += step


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
