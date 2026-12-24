import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(X, OUT, dim, M, D, K: tl.constexpr, D_pow2: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, D_pow2)
    mask = offs < D
    ptr = X + row * dim + offs
    x = tl.load(ptr, mask=mask, other=float('-inf'))

    # softmax over dim
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p = tl.where(mask, p, float('-inf'))

    # gather top-K values via iterative argmax
    k_offs = tl.arange(0, K)
    acc = tl.full((K,), float('-inf'), dtype=p.dtype)
    for k in tl.static_range(K):
        am = tl.argmax(p, axis=0)
        top = tl.sum(tl.where(offs == am, p, 0.0), axis=0)
        acc = tl.where(k_offs == k, top, acc)
        p = tl.where(offs == am, float('-inf'), p)

    out_offs = k_offs
    tl.store(OUT + row * K + out_offs, acc, mask=out_offs < K)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        nd = x.dim()
        D = x.shape[dim]
        K = 2
        if nd == 1:
            M = 1
            base = x
        else:
            M = 1
            for i in range(nd):
                if i != dim:
                    M *= x.shape[i]
            base = x.view(M, D)
        out = torch.empty(M, K, device=x.device, dtype=x.dtype)
        D_pow2 = _next_pow2(D)
        _softmax_topk_kernel[(M,)](base, out, dim, M, D, K=K, D_pow2=D_pow2)
        if nd == 1:
            return out.view(K)
        shape = [1] * nd
        shape[dim] = K
        for i in range(nd):
            if i != dim:
                shape[i] = x.shape[i]
        return out.view(shape)
