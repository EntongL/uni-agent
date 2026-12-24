import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_elu_kernel(X, Y, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    r = 1.0 / tl.sqrt(x)
    # ELU(r) = r if r >= 0 else alpha * (exp(r) - 1)
    exp_r = tl.exp(r)
    elu = tl.where(r >= 0, r, alpha * (exp_r - 1.0))
    y_ptr = Y + block_offset
    tl.store(y_ptr, elu, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_elu_kernel[grid](x, y, self.alpha, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
