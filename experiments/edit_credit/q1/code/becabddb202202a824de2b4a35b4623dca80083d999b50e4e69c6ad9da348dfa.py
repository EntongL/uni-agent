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
    # Chunk over the r-axis to keep the 2D temp bounded (CHUNK x BLOCK).
    rank = tl.zeros([BLOCK], dtype=x.dtype)
    for c in tl.range(0, BLOCK, CHUNK):
        ridx = c + tl.arange(0, CHUNK)
        xr = tl.load(x_ptr + ridx, mask=ridx < N, other=float('inf'))  # [CHUNK]
        M = (xr[:, None] < x[None, :])  # [CHUNK, BLOCK]
        rank += tl.sum(M.to(x.dtype), axis=0)  # [BLOCK]
    # sorted[r] = x[j] where rank[j] == r  (1D gather via sum)
    sorted_vals = tl.sum(x * (rank == offs).to(x.dtype), axis=0)
    result = tl.minimum(tl.maximum(sorted_vals, 0.0), 6.0)
    tl.store(out_ptr + offs, result, mask=mask)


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
