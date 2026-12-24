import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _per_batch_cosine_kernel(x1_ptr, x2_ptr, out_ptr,
                             M, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(0)
    base = (n * M).to(tl.int64)
    dot = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    na = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    nb = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in tl.range(0, M, BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        a = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        dot += a * b
        na += a * a
        nb += b * b
    dot = tl.sum(dot, axis=0)
    na = tl.sum(na, axis=0)
    nb = tl.sum(nb, axis=0)
    tl.store(out_ptr + n, dot / tl.sqrt(na * nb))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        ndim = x1.dim()
        s = self.flatten_start_dim % ndim
        e = self.flatten_end_dim % ndim
        if s < 0:
            s += ndim
        if e < 0:
            e += ndim
        B = 1
        for d in range(0, s):
            B *= x1.shape[d]
        M = 1
        for d in range(s, e + 1):
            M *= x1.shape[d]
        x1f = x1.reshape(B, M)
        x2f = x2.reshape(B, M)
        out = torch.empty(B, dtype=torch.float32, device=x1.device)
        BLOCK_SIZE = 1024
        _per_batch_cosine_kernel[(B,)](x1f, x2f, out, M,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
