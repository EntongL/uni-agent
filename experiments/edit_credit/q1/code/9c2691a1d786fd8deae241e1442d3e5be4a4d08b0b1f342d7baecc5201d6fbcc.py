import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_diff_kernel(X1, X2, OUT, N, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    r = tl.arange(0, B)
    mask = r < N
    a = tl.load(X1 + base + r, mask=mask, other=1.0)
    b = tl.load(X2 + base + r, mask=mask, other=1.0)
    d = a - b
    s = tl.prod(d, axis=0)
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
