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
    # Program 0 owns every column (BLOCK_N >= N, masked). It walks rows
    # i = 0..M-1 in order, multiplying a per-column running accumulator. This
    # preserves the strict prefix-product dependency along dim 0 while keeping
    # the column dimension vectorised in registers.
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N

    acc = tl.full((BLOCK_N,), 1.0, dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, M):
        row_off = i * N + cols
        vals = tl.load(x_ptr + row_off, mask=col_mask, other=1.0)
        acc = acc * vals
        tl.store(out_ptr + row_off, acc, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        was_1d = (x.dim() == 1)
        if was_1d:
            M = x.shape[0]
            N = 1
            src = x.view(M, 1)
        else:
            M = x.shape[0]
            N = x.shape[1]
            src = x

        out = torch.empty_like(src)

        # N >= 1 for any valid tensor, so next_power_of_2(N) is a power of two
        # that is already >= N and >= 1: a single masked column tile covers all
        # columns. Fixed grid of one program (well under the 65535 ceiling).
        BLOCK_N = triton.next_power_of_2(N)
        grid = (1,)

        _cumprod_dim0_kernel[grid](src, out, M, N, BLOCK_N=BLOCK_N)

        if was_1d:
            return out.view(M)
        return out
