import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_elu_kernel(x_ptr, out_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.rsqrt(x)
    # ELU: y if y > 0 else alpha * exp(y) - alpha
    elu = tl.where(y > 0, y, alpha * tl.exp(y) - alpha)
    tl.store(out_ptr + offsets, elu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha):
        super().__init__()
        self.in_features = in_features
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_elu_kernel[grid](x, out, n_elements, self.alpha, BLOCK_SIZE=BLOCK_SIZE)
        return out
