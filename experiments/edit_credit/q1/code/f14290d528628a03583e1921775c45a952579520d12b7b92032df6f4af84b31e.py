import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, K, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + row * K + offs)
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
    tl.store(OUT + row * 2 + offs, out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        K = x.shape[dim]
        N = x.numel() // K
        if dim == x.dim() - 1 and K <= 1024:
            out = torch.empty((N, 2), dtype=x.dtype, device=x.device)
            _softmax_topk2_kernel[(N,)](x, out, K, N=K)
            return out
        sm = torch.softmax(x, dim=dim)
        topk, _ = torch.topk(sm, k=2, dim=dim)
        return topk


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]
