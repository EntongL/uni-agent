import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    N, dim,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    result = e / s
    # output shape: for dim=0 -> [1, N] (each row scaled), write result to out[row, 0]
    # for dim=1 -> [N, 1] (each col scaled), write result to out[0, row]
    if dim == 0:
        tl.store(out_ptr + row * 1, result)
    else:
        tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        N = cols if self.dim == 1 else rows
        if self.dim == 0:
            out = torch.empty((1, rows), dtype=x.dtype, device=x.device)
            grid = (rows,)
        else:
            out = torch.empty((cols, 1), dtype=x.dtype, device=x.device)
            grid = (cols,)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_unsqueeze_kernel[grid](
            x, out, N, self.dim, BLOCK_N=BLOCK_N,
        )
        return out
