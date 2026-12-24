import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_clamp_kernel(x_ptr, y_ptr, o_ptr, N, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    base = row.to(tl.int64) * D
    x_ptrs = x_ptr + base + offs
    y_ptrs = y_ptr + base + offs
    xv = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptrs, mask=mask, other=0.0).to(tl.float32)
    num = tl.sum(xv * yv, axis=0)
    den = tl.sqrt(tl.sum(xv * xv, axis=0) * tl.sum(yv * yv, axis=0))
    res = tl.where(den == 0.0, 0.0, num / den)
    res = tl.clamp(res, 0.0, 1.0)
    tl.store(o_ptr + row, res.to(o_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        N, D = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _cosine_clamp_kernel[(N,)](x, y, out, N, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
