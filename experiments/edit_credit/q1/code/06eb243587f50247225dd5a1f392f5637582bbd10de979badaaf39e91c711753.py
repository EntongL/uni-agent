import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_elu_kernel(X, Y, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = 1.0 / tl.sqrt(x)
    # ELU: r if r >= 0 else alpha * (exp(r) - 1)
    exp_r = tl.exp(r)
    elu = tl.where(r >= 0, r, alpha * (exp_r - 1.0))
    tl.store(Y + offsets, elu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha):
        super().__init__()
        self.in_features = in_features
        self.alpha = alpha

    def forward(self, x):
        alpha = self.alpha
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_elu_kernel[grid](x, y, alpha, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
