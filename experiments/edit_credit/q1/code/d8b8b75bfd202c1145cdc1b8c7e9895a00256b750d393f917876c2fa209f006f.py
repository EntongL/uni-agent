import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    M, N, dim,
    clip_value,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # x has shape (M, N). Output has shape (M, 3, N) when dim==0
    # or (3, M, N) when dim==1. Reference default dim=0.
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rows = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]

    vals = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)

    if dim == 0:
        # out shape (3, M, N); out[k, m, n]
        for k in tl.static_range(3):
            tl.store(out_ptr + k * M * N + rows[:, None] * N + cols[None, :],
                     vals, mask=mask)
    else:
        # out shape (M, 3, N); out[m, k, n]
        for k in tl.static_range(3):
            tl.store(out_ptr + rows[:, None] * (3 * N) + k * N + cols[None, :],
                     vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((3, M, N) if self.stack_dimension == 0 else (M, 3, N),
                          dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _clip_stack_kernel[grid](
            x, out, M, N, self.stack_dimension, self.clip_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
