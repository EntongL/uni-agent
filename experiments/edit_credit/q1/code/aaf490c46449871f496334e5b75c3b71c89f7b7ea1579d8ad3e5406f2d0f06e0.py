import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    # All temporaries are [CHUNK] or [CHUNK, CHUNK]; never mix BLOCK and CHUNK
    # operands in a single expression (this Triton build cannot reconcile them).
    # out[r] = x[j] where rank[j] == r.  Since ranks are a permutation of 0..N-1,
    # that j is the unique argmin over j of |rank[j] - r|.
    for rc in tl.range(0, BLOCK, CHUNK):
        ridx = rc + tl.arange(0, CHUNK)
        rmask = ridx < N
        r = tl.load(x_ptr + ridx, mask=rmask, other=0.0)  # [CHUNK]
        best = tl.full([CHUNK], float('inf'), dtype=r.dtype)  # [CHUNK]
        for jc in tl.range(0, BLOCK, CHUNK):
            jidx = jc + tl.arange(0, CHUNK)
            xj = tl.load(x_ptr + jidx, mask=jidx < N, other=float('inf'))  # [CHUNK]
            # rank[j] = number of elements strictly smaller than x[j].
            rj = tl.zeros([CHUNK], dtype=xj.dtype)
            for kc in tl.range(0, BLOCK, CHUNK):
                kidx = kc + tl.arange(0, CHUNK)
                xk = tl.load(x_ptr + kidx, mask=kidx < N, other=float('inf'))  # [CHUNK]
                rj += tl.sum((xk[:, None] < xj[None, :]).to(xj.dtype), axis=0)  # [CHUNK]
            dist = tl.abs(rj[None, :] - r[:, None])  # [CHUNK, CHUNK]
            dist = tl.where(jidx[None, :] < N, dist, float('inf'))
            m = tl.min(dist, axis=1)  # [CHUNK]
            sel = (dist == m[:, None]) & (xj[None, :] < best[:, None])
            best = tl.max(tl.where(sel, xj[None, :], 0.0), axis=1)  # [CHUNK]
        result = tl.minimum(tl.maximum(best, 0.0), 6.0)
        tl.store(out_ptr + ridx, result, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _sort_relu6_kernel[(1,)](x, out, N, BLOCK=BLOCK, CHUNK=128)
        return out
