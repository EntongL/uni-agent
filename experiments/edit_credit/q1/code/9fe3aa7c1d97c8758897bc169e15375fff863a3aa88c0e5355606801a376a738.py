import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus(x) = ln(1 + exp(x))
    result = tl.log(1.0 + tl.exp(x))
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_detached = torch.detach(x)
        out = torch.empty_like(x_detached)
        x_shape = x_detached.shape
        x_flat = x_detached.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
