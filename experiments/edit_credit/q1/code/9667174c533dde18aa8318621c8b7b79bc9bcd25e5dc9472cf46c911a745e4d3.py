import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=mask)
    r = tl.sqrt(x)
    # numerically stable softplus: max(x,0) - log1p(exp(-|x|))
    r_abs = tl.abs(r)
    softplus = tl.maximum(r, 0.0) - tl.log1p(tl.exp(-r_abs))
    tl.store(out_ptr + block_offsets, softplus, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
