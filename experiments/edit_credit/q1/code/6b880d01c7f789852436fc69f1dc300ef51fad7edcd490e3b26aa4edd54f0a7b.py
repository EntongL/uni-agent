import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fold_scalar(x, B: tl.constexpr):
    if B > 1:
        y = tl.reshape(x, (B // 2, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 2:
        y = tl.reshape(x, (B // 4, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 4:
        y = tl.reshape(x, (B // 8, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 8:
        y = tl.reshape(x, (B // 16, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 16:
        y = tl.reshape(x, (B // 32, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 32:
        y = tl.reshape(x, (B // 64, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    if B > 64:
        y = tl.reshape(x, (B // 128, 2))
        y0, y1 = tl.split(y)
        x = y0 * y1
    return x


@triton.jit
def _row_prod_diff_kernel(X1, X2, OUT, N, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    r = tl.arange(0, B)
    mask = r < N
    a = tl.load(X1 + base + r, mask=mask, other=1.0)
    b = tl.load(X2 + base + r, mask=mask, other=1.0)
    d = a - b
    s = _fold_scalar(d, B)
    tl.store(OUT + row + tl.arange(0, 1), s + tl.zeros((1,), dtype=s.dtype))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        B = triton.next_power_of_2(N)
        _row_prod_diff_kernel[(M,)](x1, x2, out, N, B=B)
        return out
