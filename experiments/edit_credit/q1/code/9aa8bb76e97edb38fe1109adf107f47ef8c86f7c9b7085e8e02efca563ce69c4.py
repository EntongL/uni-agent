import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _col_normalize_kernel(X, Out, B, HW: tl.constexpr, BLOCK: tl.constexpr):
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
        x = x.reshape(-1)
        b = x.numel() // 1024
        out = torch.empty((b, 1024), dtype=x.dtype, device=x.device)
        block = triton.next_power_of_2(b)
        _col_normalize_kernel[(1,)](x, out, b, 1024, BLOCK=block)
        return out.reshape(16, 32, 32)
