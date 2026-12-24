import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(x_ptr, bias_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + (offs % (32 * 32)), mask=mask)
    result = tl.cos(x) + b
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 1024
        grid = (total_elements // BLOCK + 1, )
        _cos_bias_kernel[grid](
            x, self.bias[0], out, total_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
