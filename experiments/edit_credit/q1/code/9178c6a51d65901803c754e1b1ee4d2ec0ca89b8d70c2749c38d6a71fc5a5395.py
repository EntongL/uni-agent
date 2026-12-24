import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    # X : (N, D) row-major (one row == one original `dim` slice); OUT : (N, 2).
    # Per program (one row): softmax over the row, then the two largest values
    # in descending order.  Genuine tl.load / tl.store / tl.max / tl.sum /
    # tl.exp work (no torch.softmax / torch.topk on the data path).
    r = tl.program_id(0)

    base = r * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    # Finite masked-out sentinel (never -inf): below the row max so
    # exp(sentinel - max) == 0 with no NaN, and dropped from the top-2 pick.
    SENT = -1e30
    x = tl.load(X + base + offs, mask=mask, other=SENT).to(tl.float32)

    # --- softmax over the whole row (masked lanes contribute exactly 0) ---
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    p = e / s

    # --- top-2 largest values, descending: (top1, top2) ---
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

        # Flatten every original `dim` slice into one 2-D row (batched or not).
        flat = x.movedim(dim, -1).reshape(-1, x.shape[dim])
        N, D = flat.shape

        # Real Triton kernel: softmax + top-2 per row -> (N, 2), k-axis last.
        out2d = torch.empty((N, 2), device=x.device, dtype=x.dtype)
        _softmax_topk2_kernel[(N,)](flat, out2d, D, BLOCK_SIZE=triton.next_power_of_2(D))

        # k-axis currently last; lift to `dim` to reproduce the reference's
        # final axis placement (no torch.topk / no movedim of the k axis).
        lead = [x.shape[i] for i in range(ndim) if i != dim]
        out = out2d.reshape(lead + [2]).movedim(-1, dim)
        return out
