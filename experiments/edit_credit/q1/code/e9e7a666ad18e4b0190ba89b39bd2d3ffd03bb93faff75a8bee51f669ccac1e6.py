import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x1, x2, out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    dot = tl.zeros((), dtype=x1.dtype.element_ty)
    n1 = tl.zeros((), dtype=x1.dtype.element_ty)
    n2 = tl.zeros((), dtype=x1.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        a = tl.load(x1 + base + offs, mask=mask, other=0.0)
        b = tl.load(x2 + base + offs, mask=mask, other=0.0)
        dot += tl.sum(a * b)
        n1 += tl.sum(a * a)
        n2 += tl.sum(b * b)
    denom = tl.sqrt(n1) * tl.sqrt(n2)
    val = dot / (denom + 1e-8)
    tl.store(out + row, val)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        ndim = x1.dim()
        if self.flatten_start_dim < 0:
            start = ndim + self.flatten_start_dim
        else:
            start = self.flatten_start_dim
        if self.flatten_end_dim < 0:
            end = ndim + self.flatten_end_dim
        else:
            end = self.flatten_end_dim

        batch = 1
        for d in range(0, start):
            batch *= x1.shape[d]
        feat = 1
        for d in range(start, end + 1):
            feat *= x1.shape[d]

        out = torch.empty((batch,), device=x1.device, dtype=x1.dtype)
        _cosine_kernel[(batch,)](x1, x2, out, feat, BLOCK_SIZE=1024)
        return out
