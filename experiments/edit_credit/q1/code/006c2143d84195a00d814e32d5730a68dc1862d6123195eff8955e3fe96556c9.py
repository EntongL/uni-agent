import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, N, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    p = e / s
    m1 = tl.max(p, 0)
    p1 = tl.where(p == m1, 0.0, p)
    m2 = tl.max(p1, 0)
    r0 = tl.maximum(m1, m2)
    r1 = tl.minimum(m1, m2)
    out0 = out_ptr + pid * K
    tl.store(out0, r0)
    tl.store(out0 + 1, r1)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        orig_ndim = x.dim()
        if self.dim < 0:
            d = orig_ndim + self.dim
        else:
            d = self.dim
        x = x.reshape(-1, orig_shape[d]).contiguous()
        N = x.shape[1]
        out = torch.empty((x.shape[0], 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_topk_kernel[(x.shape[0],)](x, out, N, 2, BLOCK_SIZE=BLOCK_SIZE)
        out = out.reshape(*orig_shape[:d], 2, *orig_shape[d + 1:])
        return out
