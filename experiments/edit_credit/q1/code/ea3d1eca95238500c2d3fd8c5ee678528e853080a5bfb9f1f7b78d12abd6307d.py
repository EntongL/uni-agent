import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, S_before, K, S_after, N: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid % K
    pid = pid // K
    idx_b = pid % S_before
    pid = pid // S_before
    idx_a = pid % S_after
    offs = tl.arange(0, N)
    mask = offs < K
    x = tl.load(X + idx_b * S_before + idx * K + idx_a * S_after + offs, mask=mask, other=float("-inf"))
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
    out = tl.where(offs == 0, top1v, top2v)
    tl.store(OUT + pid * 2 + offs, out, mask=offs < 2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        nd = x.dim()
        K = x.shape[dim]
        N = triton.next_power_of_2(max(K, 2))
        S_before = math.prod(x.shape[:dim]) if dim > 0 else 1
        S_after = math.prod(x.shape[dim + 1:]) if dim + 1 < nd else 1
        Nrows = S_before * S_after
        out = torch.empty((Nrows, 2), dtype=x.dtype, device=x.device)
        _softmax_topk2_kernel[(Nrows * K,)](x, out, S_before, K, S_after, N=N)
        out = out.reshape((S_before, K, S_after)).transpose(1, 0)
        if dim > 0:
            out = out.transpose(0, 1)
        if dim + 1 < nd:
            out = out.reshape(x.shape[:dim + 1] + (2,) + x.shape[dim + 1:])
        return out


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]
