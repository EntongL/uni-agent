import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_similarity_kernel(x1_ptr, x2_ptr, out_ptr, k, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < k
    a = tl.load(x1_ptr + row * k + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + row * k + offs, mask=mask, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sum(a * a)
    nb = tl.sum(b * b)
    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom < eps, eps, denom)
    tl.store(out_ptr + row, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        ndim = x1.dim()
        s = self.flatten_start_dim
        e = self.flatten_end_dim
        if s < 0:
            s = s + ndim
        if e < 0:
            e = e + ndim
        front = 1
        for i in range(s):
            front = front * x1.shape[i]
        feat = 1
        for i in range(s, e + 1):
            feat = feat * x1.shape[i]
        n = front
        k = feat
        out = torch.empty(n, device=x1.device, dtype=x1.dtype)
        _flatten_cosine_similarity_kernel[(n,)](x1, x2, out, k, 1e-8, BLOCK_SIZE=1024)
        return out
