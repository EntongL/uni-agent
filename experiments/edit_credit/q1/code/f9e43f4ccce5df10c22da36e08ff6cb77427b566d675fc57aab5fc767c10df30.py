import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_add_params_kernel(x_ptr, out_ptr, params_ptr, n_elements, num_params, BLOCK: tl.constexpr, PBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    poffs = tl.arange(0, PBLOCK)
    pmask = poffs < num_params
    params = tl.load(params_ptr + poffs, mask=pmask, other=0.0)
    total = tl.sum(params)
    x += total
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.param_dict = nn.ParameterDict()
        for i in range(num_parameters):
            self.param_dict.update({"param_%d" % i: nn.Parameter(torch.randn(1))})
        self.num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        params = torch.stack([p.reshape(()) for p in self.param_dict.values()])
        n_elements = x.numel()
        BLOCK = 1024
        PBLOCK = 32
        grid = (triton.cdiv(n_elements, BLOCK),)
        _relu_add_params_kernel[grid](
            x, out, params, n_elements, self.num_parameters, BLOCK=BLOCK, PBLOCK=PBLOCK,
        )
        return out
