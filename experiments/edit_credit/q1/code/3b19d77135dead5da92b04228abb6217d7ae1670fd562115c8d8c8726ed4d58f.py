import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(
    x_ptr, out_ptr,
    R, C, dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if dim == 0:
        # softmax over R rows for column pid; out [1, R, C]
        offs = tl.arange(0, BLOCK)
        mask = offs < R
        x = tl.load(x_ptr + offs * C + pid, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        result = e / s
        tl.store(out_ptr + offs * C + pid, result, mask=mask)
    else:
        # softmax over C cols for row pid; out [R, 1, C]
        offs = tl.arange(0, BLOCK)
        mask = offs < C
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
            out = torch.empty((1, rows, cols), dtype=x.dtype, device=x.device)
            grid = (cols,)
            BLOCK = triton.next_power_of_2(rows)
        else:
            out = torch.empty((rows, 1, cols), dtype=x.dtype, device=x.device)
            grid = (rows,)
            BLOCK = triton.next_power_of_2(cols)
        _softmax_unsqueeze_kernel[grid](
            x, out, rows, cols, self.dim, BLOCK=BLOCK,
        )
        return out
