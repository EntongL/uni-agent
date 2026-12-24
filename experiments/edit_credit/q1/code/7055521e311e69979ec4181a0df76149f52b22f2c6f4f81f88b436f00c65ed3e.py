import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    # X : (N, D) row-major ; OUT : (N, 2) row-major
    # Each program computes, for one row, the two largest softmax values.
    r = tl.program_id(0)

    base = r * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    # Finite (not -inf) masked-out sentinel: keeps masked lanes below the row
    # max so exp(sentinel - max) == 0 with no NaN, and it is excluded from the
    # top-2 selection by the mask below.
    SENT = -1e30
    x = tl.load(X + base + offs, mask=mask, other=SENT).to(tl.float32)

    # --- softmax over the whole row (masked lanes contribute exactly 0) ---
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    inv = 1.0 / s
    p = e * inv

    # --- top-2 largest values, stored in descending order (top1, top2) ---
    neg_inf = float("-inf")
    p2 = tl.where(mask, p, neg_inf)
    v1 = tl.max(p2, 0)
    m1 = p2 > v1
    q1 = tl.where(m1, p2, neg_inf)
    v2 = tl.max(q1, 0)

    tl.store(OUT + r * 2, v1)
    tl.store(OUT + r * 2 + 1, v2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim = ndim + dim

        # Reduce the softmax/topk dim to the last axis.
        x2d = x.movedim(dim, -1).reshape(-1, x.shape[dim])
        N, D = x2d.shape

        out2d = torch.empty((N, 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _softmax_topk2_kernel[(N,)](x2d, out2d, D, BLOCK_SIZE=BLOCK_SIZE)

        # out2d has the k-axis last; reshape to (..., 2) then move k back to `dim`.
        klast = [s for s in x.shape if s != x.shape[dim]] + [2]
        out = out2d.reshape(klast)
        out = out.movedim(-1, dim)
        return out
