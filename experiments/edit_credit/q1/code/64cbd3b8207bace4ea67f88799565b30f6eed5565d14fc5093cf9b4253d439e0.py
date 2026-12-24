import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    start = pid_m * BLOCK_M

    offs_n = tl.arange(0, BLOCK_N)
    nmask = offs_n < N

    # running product carried from previous programs via OUT at row start-1
    if pid_m == 0:
        run = tl.full((BLOCK_N,), 1.0, dtype=X.dtype.element_ty)
    else:
        prev_row = start - 1
        run = tl.load(OUT + prev_row * N + offs_n, mask=nmask, other=1.0)

    acc = run
    for i in tl.static_range(BLOCK_M):
        row = start + i
        rowmask = (row < M) & nmask
        xrow = tl.load(X + row * N + offs_n, mask=rowmask, other=1.0)
        acc = acc * xrow
        tl.store(OUT + row * N + offs_n, acc, mask=rowmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 4
        grid_m = triton.cdiv(M, BLOCK_M)
        _cumprod_dim0_kernel[(grid_m,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
