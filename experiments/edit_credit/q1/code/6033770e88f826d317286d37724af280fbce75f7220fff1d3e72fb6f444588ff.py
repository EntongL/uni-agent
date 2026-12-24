import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_scale_kernel(x_ptr, scale_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elements
    x = tl.load(x_ptr + offs, mask=mask)
    row = offs // 1024
    col = offs % 1024
    s = tl.load(scale_ptr + col)
    result = tl.sqrt(x) * s
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_dict):
        super().__init__()
        self.params = nn.ParameterDict(param_dict)

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(total_elements, BLOCK),)
        _sqrt_scale_kernel[grid](x, self.params["scale"], out, total_elements, BLOCK=BLOCK)
        return out
