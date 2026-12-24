import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_and_kernel(x_ptr, y_ptr, out_ptr, n, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    norm = tl.maximum(norm, eps)
    xn = x / norm
    result = (xn != 0) & (y != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, p, eps):
        super().__init__()
        self.dim = dim
        self.p = p
        self.eps = eps

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _normalize_and_kernel[grid](x, y, out, n, self.eps, BLOCK=BLOCK)
        return out
