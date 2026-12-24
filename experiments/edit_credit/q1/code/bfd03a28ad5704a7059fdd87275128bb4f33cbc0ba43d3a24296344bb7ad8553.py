import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(
    x_ptr,
    out_ptr,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # One program handles a block of columns. For each column in the block we
    # perform a strictly sequential prefix product over the M rows (dim 0).
    pid = tl.program_id(0)
    col0 = pid * BLOCK_N
    cols = col0 + tl.arange(0, BLOCK_N)
    col_mask = cols < N

    # x is laid out (M, N) row-major. Address of x[i, c] = i * N + c.
    # We keep a running accumulator vector across the BLOCK_N columns and walk
    # rows i = 0..M-1 in order, which preserves the prefix dependency.
    acc = tl.full((BLOCK_N,), 1.0, dtype=x_ptr.dtype.element_ty)
    base = cols  # c offset for row 0
    for i in tl.range(0, M):
        vals = tl.load(x_ptr + i * N + cols, mask=col_mask, other=1.0)
        acc = acc * vals
        tl.store(out_ptr + i * N + cols, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            M = x.shape[0]
            N = 1
            src = x.view(M, 1)
        else:
            M = x.shape[0]
            N = x.shape[1]
            src = x

        out = torch.empty_like(src)

        # Choose a block of columns per program; keep program count modest.
        # N is small here; pick BLOCK_N as a power of two >= N capped, then a
        # fixed grid looping tiles over the column dimension.
        BLOCK_N = max(triton.next_power_of_2(max(1, N)), 1)
        # fixed grid of programs over column tiles
        num_col_tiles = triton.cdiv(N, BLOCK_N)
        # cap programs well below 65535
        grid = (num_col_tiles,)

        _cumprod_dim0_kernel[grid](src, out, M, N, BLOCK_N=BLOCK_N)

        if x.dim() == 1:
            return out.view(M)
        return out
