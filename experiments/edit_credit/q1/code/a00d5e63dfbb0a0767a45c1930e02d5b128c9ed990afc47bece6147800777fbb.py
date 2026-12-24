import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # Rank-based sort, chunked over the r-axis to bound the 2D temp size.
    # rank[j] = number of r with x[r] < x[j]
    # sorted[r] = x[j] where rank[j] == r
    rank = tl.zeros([BLOCK], dtype=x.dtype)
    for c in tl.range(0, BLOCK, CHUNK):
        ridx = c + tl.arange(0, CHUNK)
        xr = tl.load(x_ptr + ridx, mask=ridx < N, other=float('inf'))  # [CHUNK]
        M = (xr[:, None] < x[None, :])  # [CHUNK(r), BLOCK(j)]
        rank += tl.sum(M.to(x.dtype), axis=0)  # [BLOCK]
    # gather: sorted[r] = sum_j x[j] * (rank[j] == r), chunked over r
    for c in tl.range(0, BLOCK, CHUNK):
        ridx = c + tl.arange(0, CHUNK)
        rank_eq = (rank[:, None] == ridx[None, :])  # [BLOCK(j), CHUNK(r)]
        contrib = tl.sum(x[:, None] * rank_eq.to(x.dtype), axis=0)  # [CHUNK]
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
