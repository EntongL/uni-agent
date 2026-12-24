import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    # Each program handles a contiguous block of columns (axis 1).
    # Sequentially walk rows i = 0..M-1, accumulating the running product
    # along dim 0 for every column in this block.
    pid = tl.program_id(0)
    col_start = pid * BLOCK_N
    cols = col_start + tl.arange(0, BLOCK_N)
    col_mask = cols < N

    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    one = tl.full((BLOCK_N,), 1, dtype=X.dtype.element_ty)
    acc = acc + one  # acc = 1.0

    for i in range(M):
        row_ptrs = X + i * N + cols
        xrow = tl.load(row_ptrs, mask=col_mask, other=0.0)
        # keep other=1.0 contribution neutral: masked columns stay 1 in acc path
        # but we only store masked cols, so multiply directly.
        acc = acc * xrow
        out_ptrs = OUT + i * N + cols
        tl.store(out_ptrs, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        num_progs = triton.cdiv(N, BLOCK_N)
        _cumprod_dim0_kernel[(num_progs,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
