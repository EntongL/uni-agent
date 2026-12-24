import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, S_before, K, S_after, N: tl.constexpr):
    pid = tl.program_id(0)
    idx_b = pid % S_before
    pid = pid // S_before
    idx_a = pid % S_after
    offs = tl.arange(0, N)
    mask = offs < K
    x = tl.load(X + idx_b * S_before * K + idx_a * S_after + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    inv = 1.0 / s
    top1 = tl.max(e, 0)
    top1v = top1 * inv
    mask1 = e == top1
    e2 = tl.where(mask1, float("-inf"), e)
    top2 = tl.max(e2, 0)
    top2v = top2 * inv
    base = idx_b * 2 * S_after + idx_a
    tl.store(OUT + base, top1v)
    tl.store(OUT + base + S_after, top2v)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        nd = x.dim()
        K = x.shape[dim]
        N = 1 << (K - 1).bit_length()
        if N < 2:
            N = 2
        S_before = math.prod(x.shape[:dim]) if dim > 0 else 1
        S_after = math.prod(x.shape[dim + 1:]) if dim + 1 < nd else 1
        Nrows = S_before * S_after
        out = torch.empty((S_before, 2, S_after), dtype=x.dtype, device=x.device)
        _softmax_topk2_kernel[(Nrows,)](x, out, S_before, K, S_after, N=N)
        return out.reshape(x.shape[:dim] + (2,) + x.shape[dim + 1:])


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]
