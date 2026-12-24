import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # Selection sort: for each position i, find the min of x[i:] and swap.
    for i in tl.range(0, BLOCK):
        orig_i = tl.sum(tl.where(offs == i, x, 0.0))
        candidates = tl.where(offs >= i, x, float('inf'))
        m = tl.min(candidates)
        idx = tl.min(tl.where(candidates == m, offs, BLOCK))
        x = tl.where(offs == i, m, x)
        x = tl.where(offs == idx, orig_i, x)
    result = tl.minimum(tl.maximum(x, 0.0), 6.0)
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
