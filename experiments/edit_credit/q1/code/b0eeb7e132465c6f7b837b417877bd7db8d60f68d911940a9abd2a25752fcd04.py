import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # y = softplus(expm1(x)), Softplus(beta=1, threshold=20)
    e = tl.exp(x) - 1.0  # expm1(x)
    # softplus(z) = max(z,0) + log1p(exp(-abs(z))), stable; clamp linear when large
    z = e
    ax = tl.abs(z)
    # torch uses expm2/log trick internally; stable formulation:
    soft = tl.where(z > 0, z + tl.math.log1p(tl.exp(-ax)), tl.math.log1p(tl.exp(ax)))
    thres_mask = z > 20
    soft = tl.where(thres_mask, z, soft)
    tl.store(Y + block_offset, soft, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_expm1_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
