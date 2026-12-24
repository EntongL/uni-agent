import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(x_ptr, bias_ptr, out_ptr, hw, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + (offs % hw), mask=mask)
    y = tl.cos(x) + b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        hw = x.shape[-1] * x.shape[-2]
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _cos_bias_kernel[grid](
            x, self.bias[0], out, hw, total, BLOCK=BLOCK,
        )
        return out
