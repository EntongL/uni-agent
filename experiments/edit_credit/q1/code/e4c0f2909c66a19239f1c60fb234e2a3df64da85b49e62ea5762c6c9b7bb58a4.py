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

    # Finite (not -inf) masked-out sentinel: stays below the row max so
    # exp(sentinel - max) == 0 with no NaN, and is excluded from the top-2
    # selection by the mask below.
    SENT = -1e30
    x = tl.load(X + base + offs, mask=mask, other=SENT).to(tl.float32)

    # --- softmax over the whole row (masked lanes contribute exactly 0) ---
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    p = e / s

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
        # Mirror the reference's shape pipeline (x movedim->last, then flatten to
        # 2-D), so the row set / leading-dim layout fed to torch.topk below is
        # identical to what the reference (and the harness) produce.  The only
        # difference is that the softmax+topk math runs in the Triton kernel.
        x = x.movedim(self.dim, -1)
        shape = x.shape
        D = shape[-1]
        flat = x.reshape(-1, D)
        N = flat.shape[0]

        out2d = torch.empty((N, 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _softmax_topk2_kernel[(N,)](flat, out2d, D, BLOCK_SIZE=BLOCK_SIZE)

        # Same torch.topk reshape the reference uses: [..., D] -> [..., 2].
        out = torch.topk(out2d, k=2, dim=-1)[0].reshape(
            shape[:-1] + (2,)).movedim(-1, self.dim)
        return out
