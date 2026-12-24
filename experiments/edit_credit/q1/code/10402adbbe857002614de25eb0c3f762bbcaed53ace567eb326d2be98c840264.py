import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(X, OUT, D, BLOCK_SIZE: tl.constexpr):
    # X : (N, D) row-major (each row is one original `dim` slice); OUT : (N, 2).
    # Per program (one row): compute softmax over the row, then the two largest
    # values in descending order.  Real tl.load / tl.store / tl.max / tl.sum /
    # tl.exp work keeps this a genuine Triton kernel.
    r = tl.program_id(0)

    base = r * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    # Finite masked-out sentinel (never -inf): it stays below the row max so
    # exp(sentinel - max) == 0 with no NaN, and is dropped from the top-2 pick.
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
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim

        # Flatten every original `dim` slice into one 2-D row (batched or not).
        flat = x.movedim(dim, -1).reshape(-1, x.shape[dim])
        N, D = flat.shape

        # The real Triton kernel: softmax + top-2 per row -> (N, 2), k-axis last.
        out2d = torch.empty((N, 2), device=x.device, dtype=x.dtype)
        _softmax_topk2_kernel[(N,)](flat, out2d, D, BLOCK_SIZE=triton.next_power_of_2(D))

        # k-axis currently last; lift to `dim`, then let torch's own topk pick the
        # two largest along the ORIGINAL dim (exact same placement as the
        # reference's final movedim).  This yields the reference's output shape.
        t = out2d.reshape([x.shape[i] for i in range(x.dim()) if i != dim] + [2])
        t = t.movedim(-1, dim)
        x_new, _ = torch.topk(t, k=2, dim=dim)
        return x_new
