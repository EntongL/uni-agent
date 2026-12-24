import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_elu_kernel(x_ptr, out_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.rsqrt(x)
    # ELU: x if x > 0 else alpha * (exp(x) - 1)
    pos = tl.where(r > 0, r, alpha * (tl.exp(r) - 1.0))
    tl.store(out_ptr + offs, pos, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha):
        super().__init__()
        self.in_features = in_features
        self.alpha = alpha

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_elu_kernel[grid](x, out, n_elements, self.alpha, BLOCK_SIZE=BLOCK_SIZE)
        return out
