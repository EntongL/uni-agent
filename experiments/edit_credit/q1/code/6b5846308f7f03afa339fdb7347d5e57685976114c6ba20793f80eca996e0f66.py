import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_dim0_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # x is [rows, N], softmax along dim=0 means softmax over rows for each column
    # out shape: [1, rows]
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs * N + col, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    result = e / s
    tl.store(out_ptr + col, result, mask=mask)


@triton.jit
def _softmax_unsqueeze_dim1_kernel(
    x_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # x is [rows, N], softmax along dim=1 means softmax over columns for each row
    # out shape: [N, 1]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    result = e / s
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        if self.dim == 0:
            N = rows
            out = torch.empty((1, rows), dtype=x.dtype, device=x.device)
            grid = (cols,)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_dim0_kernel[grid](
                x, out, N, BLOCK_N=BLOCK_N,
            )
        else:
            N = cols
            out = torch.empty((cols, 1), dtype=x.dtype, device=x.device)
            grid = (rows,)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_dim1_kernel[grid](
                x, out, N, BLOCK_N=BLOCK_N,
            )
        return out
