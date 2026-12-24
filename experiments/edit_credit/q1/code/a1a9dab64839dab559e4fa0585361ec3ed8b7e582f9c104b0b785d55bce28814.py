import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _col_normalize_kernel(X, Out, B, HW, BLOCK: tl.constexpr):
    # X, Out: (B, HW) contiguous. Normalize each column over the B rows.
    b = tl.arange(0, BLOCK)
    mask = b < B
    hw = tl.arange(0, HW)
    x = tl.load(X + b[:, None] * HW + hw[None, :],
                mask=mask[:, None], other=0.0)
    ss = tl.sum(x * x, axis=0)
    norm = tl.sqrt(ss)
    y = x / norm[None, :]
    tl.store(Out + b[:, None] * HW + hw[None, :], y, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        b, hw = x.shape
        out = torch.empty_like(x)
        block = triton.next_power_of_2(b)
        _col_normalize_kernel[(1,)](x, out, b, hw, BLOCK=block)
        return out
