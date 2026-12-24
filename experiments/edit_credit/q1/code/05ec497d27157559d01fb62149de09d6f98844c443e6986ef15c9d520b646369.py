import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_add_const_kernel(x_ptr, out_ptr, n_elements, c, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0) + c
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.param_dict = nn.ParameterDict()
        for i in range(num_parameters):
            self.param_dict.update({"param_%d" % i: nn.Parameter(torch.randn(1))})
        self.num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        c = float(sum(p.item() for p in self.param_dict.values()))
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _relu_add_const_kernel[grid](x, out, n_elements, c, BLOCK=BLOCK)
        return out
