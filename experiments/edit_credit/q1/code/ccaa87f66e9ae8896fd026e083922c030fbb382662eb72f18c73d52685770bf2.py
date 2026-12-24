import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_elu_kernel(x_ptr, out_ptr, n_elements, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.rsqrt(x)
    # ELU: y if y >= 0 else alpha * (exp(y) - 1)
    result = tl.where(y >= 0, y, alpha * (tl.exp(y) - 1.0))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _rsqrt_elu_kernel[grid](x, out, n_elements, self.alpha, BLOCK=BLOCK)
        return out
