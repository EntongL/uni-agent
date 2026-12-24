import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    N, C, dim,
    BLOCK_N: tl.constexpr,
):
    # x is [R, C]. softmax along dim, then unsqueeze at dim.
    # dim=0: softmax over rows (R) for each col, out shape [1, R, C]
    # dim=1: softmax over cols (C) for each row, out shape [R, 1, C]
    pid = tl.program_id(0)
    if dim == 0:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + offs * C + pid, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        result = e / s
        tl.store(out_ptr + offs * C + pid, result, mask=mask)
    else:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + pid * C + offs, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        result = e / s
        tl.store(out_ptr + pid * C + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        if self.dim == 0:
            N = rows
            out = torch.empty((1, rows, cols), dtype=x.dtype, device=x.device)
            grid = (cols,)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_kernel[grid](
                x, out, N, cols, self.dim, BLOCK_N=BLOCK_N,
            )
        else:
            N = cols
            out = torch.empty((rows, 1, cols), dtype=x.dtype, device=x.device)
            grid = (rows,)
            BLOCK_N = triton.next_power_of_2(N)
            _softmax_unsqueeze_kernel[grid](
                x, out, N, cols, self.dim, BLOCK_N=BLOCK_N,
            )
        return out
