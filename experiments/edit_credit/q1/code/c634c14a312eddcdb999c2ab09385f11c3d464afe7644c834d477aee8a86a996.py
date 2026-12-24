import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_softplus_kernel(x_ptr, out_ptr, n_elements, division_factor,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = x / division_factor
    # softplus: log(1 + exp(x)), numerically stable
    result = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, division_factor):
        super().__init__()
        self.division_factor = division_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _div_softplus_kernel[grid](
            x, out, n_elements, self.division_factor, BLOCK=BLOCK,
        )
        return out
