import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr,
                         stride_rm, stride_rn,
                         out_rm, out_rn,
                         rows, cols,
                         BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    rn = pid_n * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask2d = (rm[:, None] < rows) & (rn[None, :] < cols)
    ptrs = x_ptr + rm[:, None] * stride_rm + rn[None, :] * stride_rn
    x = tl.load(ptrs, mask=mask2d, other=0.0)
    x_max = tl.max(x, axis=1)
    e = tl.exp(x - x_max[:, None])
    e_sum = tl.sum(e, axis=1)
    mean = e_sum / cols
    optr = out_ptr + rm[:, None] * out_rm + rn[None, :] * out_rn
    tl.store(optr, mean[:, None], mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            # softmax/mean along dim 0 -> reduce over cols = M, output size N
            rows, cols = N, M
            stride_rm, stride_rn = 1, M
            out_rm, out_rn = M, 1
        else:
            # softmax/mean along dim 1 -> reduce over cols = N, output size M
            rows, cols = M, N
            stride_rm, stride_rn = N, 1
            out_rm, out_rn = 1, M
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_ROWS = 32
        BLOCK_COLS = 16
        grid = (triton.cdiv(rows, BLOCK_ROWS), triton.cdiv(cols, BLOCK_COLS))
        _softmax_mean_kernel[grid](
            x, out, stride_rm, stride_rn, out_rm, out_rn, rows, cols,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
