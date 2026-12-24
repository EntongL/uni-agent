import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # rank[j] = number of elements strictly smaller than x[j]
    # (1D sum of comparisons; no 2D temporaries, no scalar indices)
    rank = tl.sum((x[None, :] < x[:, None]).to(x.dtype), axis=1)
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
        _sort_relu6_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
