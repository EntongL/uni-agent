import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(0, n_elements, num_progs * BLOCK):
        offs = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        isnan = x != x
        y = tl.where(isnan, 1.0, 0.0)
        result = tl.log(1.0 + tl.exp(y))
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _isnan_softplus_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
