import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # rank[j] = number of elements strictly smaller than x[j].
    # Tile both axes (CHUNK x CHUNK) to keep the 2D temp bounded.
    rank = tl.zeros([BLOCK], dtype=x.dtype)
    for jc in tl.range(0, BLOCK, CHUNK):
        jidx = jc + tl.arange(0, CHUNK)
        xj = tl.load(x_ptr + jidx, mask=jidx < N, other=float('inf'))  # [CHUNK]
        for rc in tl.range(0, BLOCK, CHUNK):
            ridx = rc + tl.arange(0, CHUNK)
            xr = tl.load(x_ptr + ridx, mask=ridx < N, other=float('inf'))  # [CHUNK]
            M = (xr[:, None] < xj[None, :])  # [CHUNK, CHUNK]
            rank += tl.sum(M.to(x.dtype), axis=0)  # [CHUNK]
    # gather: sorted[r] = x[j] where rank[j] == r, tiled over r.
    for rc in tl.range(0, BLOCK, CHUNK):
        ridx = rc + tl.arange(0, CHUNK)
        contrib = tl.zeros([CHUNK], dtype=x.dtype)
        for jc in tl.range(0, BLOCK, CHUNK):
            jidx = jc + tl.arange(0, CHUNK)
            xj = tl.load(x_ptr + jidx, mask=jidx < N, other=float('inf'))  # [CHUNK]
            rj = tl.sum(tl.where(jidx[None, :] == offs[:, None], rank[None, :], 0.0), axis=1)  # [CHUNK]
            contrib += tl.sum(xj[None, :] * (rj[None, :] == ridx[:, None]).to(x.dtype), axis=1)  # [CHUNK]
        result = tl.minimum(tl.maximum(contrib, 0.0), 6.0)
        tl.store(out_ptr + ridx, result, mask=ridx < N)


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
