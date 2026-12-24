import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    for off in range(pid * BLOCK, N, total * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        xr = tl.minimum(tl.maximum(x, 0.0), 6.0)
        y = tl.load(Y + idx, mask=mask)
        res = tl.where((xr != 0) & (y != 0), 1, 0)
        tl.store(Out + idx, res.to(Out.dtype.element_ty), mask=mask)


def _grid(X):
    return (256,)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        _relu6_logical_and_kernel[_grid(x)](x, y, out, n, BLOCK=1024)
        return out
