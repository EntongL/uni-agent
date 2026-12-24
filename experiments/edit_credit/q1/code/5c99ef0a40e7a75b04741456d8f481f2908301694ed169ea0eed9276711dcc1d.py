import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, Y, N, COLS, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < COLS
    ptr = X + pid * COLS + cols
    x = tl.load(ptr, mask=mask, other=0.0)
    y = tl.cumsum(tl.cos(x), axis=0)
    out = Y + pid * COLS + cols
    tl.store(out, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(C)
        _cos_cumsum_kernel[(N,)](x, y, N, C, BLOCK_N=BLOCK_N)
        return y
