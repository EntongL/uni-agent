import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # 1D insertion sort using only scalar extractions (tl.sum) and
    # vector writes (tl.where). No 2D temporaries.
    for i in tl.range(1, BLOCK):
        key = tl.sum(tl.where(offs == i, x, 0.0))
        j = i - 1
        while j >= 0:
            vj = tl.sum(tl.where(offs == j, x, 0.0))
            if vj > key:
                x = tl.where(offs == (j + 1), vj, x)
                x = tl.where(offs == j, key, x)
                j = j - 1
            else:
                j = -1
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
