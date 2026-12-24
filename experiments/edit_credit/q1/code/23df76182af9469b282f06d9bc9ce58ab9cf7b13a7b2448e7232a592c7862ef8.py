import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_add_kernel(x_ptr, param_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    p = tl.load(param_ptr, mask=mask, other=0.0)
    out = x * x + p
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, parameter_dict_size):
        super().__init__()
        self.parameter_dict = nn.ParameterDict()
        self.parameter_dict.update({"param": nn.Parameter(torch.randn(parameter_dict_size))})

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _square_add_kernel[grid](x, self.parameter_dict["param"], out, n_elements, BLOCK=BLOCK)
        return out
