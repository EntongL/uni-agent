import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    res = (x == float("-inf")).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        x = x.contiguous()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)
        n = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isneginf_kernel[grid](x_flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
