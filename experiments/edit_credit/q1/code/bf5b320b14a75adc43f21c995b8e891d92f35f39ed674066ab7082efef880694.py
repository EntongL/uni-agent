import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_argmax_kernel(x_ptr, weight_ptr, out_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < dim
    x = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0)
    w = tl.load(weight_ptr + offs, mask=mask, other=1.0)
    var = tl.sum(x * x) / dim
    inv = tl.math.rsqrt(var + eps)
    y = x * inv * w
    y = tl.where(mask, y, float('-inf'))
    max_val = tl.max(y)
    max_idx = tl.argmax(y, axis=0)
    tl.store(out_ptr + row, max_idx)


class ModelNew(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.int64)
        _rmsnorm_argmax_kernel[(x.shape[0],)](
            x, self.weight, out, self.dim, self.eps,
            BLOCK=self.dim,
        )
        return out
