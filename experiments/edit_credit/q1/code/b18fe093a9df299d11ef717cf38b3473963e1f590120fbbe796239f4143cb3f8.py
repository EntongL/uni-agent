import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    res = x == float("-inf")
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        for param in self.params:
            out = torch.empty_like(x, dtype=torch.bool)
            x = x.contiguous()
            out = out.contiguous()
            n_elements = x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
            x = out
        return x
