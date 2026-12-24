import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(x_ptr, out_ptr, n_rows, cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * n_rows
    row_end = tl.minimum(row_start + n_rows, tl.num_programs(0) * n_rows)
    for r in range(row_start, row_end):
        col_offsets = tl.arange(0, BLOCK)
        mask = col_offsets < cols
        x = tl.load(x_ptr + r * cols + col_offsets, mask=mask, other=float("-inf"))
        x = x.to(tl.float32)
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        tl.store(out_ptr + r, s.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        n_rows = x2.shape[0]
        cols = x2.shape[1]
        out = torch.empty(n_rows, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        grid = (256,)
        _softmax_sum_kernel[grid](x2, out, n_rows, cols, BLOCK=BLOCK, num_warps=4)
        return out.reshape(shape[:-1])
