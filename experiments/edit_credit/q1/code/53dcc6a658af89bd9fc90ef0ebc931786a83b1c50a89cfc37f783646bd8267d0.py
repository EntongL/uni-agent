import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        y = tl.load(Y + idx, mask=mask)
        xr = tl.minimum(tl.maximum(x, 0.0), 6.0)
        # logical_and of relu6(x) and y: nonzero(xr) & nonzero(y) -> 1 else 0
        result = tl.where((xr != 0) & (y != 0), 1.0, 0.0)
        tl.store(Out + idx, result, mask=mask)


def _launch(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (256,)
    _relu6_logical_and_kernel[grid](x, y, out, n, BLOCK=4096)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _launch(x, y)
