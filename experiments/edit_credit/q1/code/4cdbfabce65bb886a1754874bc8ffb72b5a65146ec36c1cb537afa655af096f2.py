import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(x1_ptr, x2_ptr, out_ptr, dim, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * dim
    dot = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    na = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    nb = tl.zeros((), dtype=x1_ptr.dtype.element_ty)
    for start in range(0, dim, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < dim
        a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0)
        b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)
    sim = dot / (tl.sqrt(na + eps) * tl.sqrt(nb + eps))
    tl.store(out_ptr + row, sim)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=flatten_start_dim, end_dim=flatten_end_dim)
        self.eps = 1e-8

    def forward(self, x1, x2):
        x1f = self.flatten(x1).contiguous()
        x2f = self.flatten(x2).contiguous()
        N, dim = x1f.shape
        out = torch.empty((N,), device=x1f.device, dtype=x1f.dtype)
        BLOCK_SIZE = 1024
        _cosine_sim_kernel[(N,)](x1f, x2f, out, dim, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
