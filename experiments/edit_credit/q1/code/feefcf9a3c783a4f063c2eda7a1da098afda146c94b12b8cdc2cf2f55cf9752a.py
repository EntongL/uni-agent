import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr,
                         stride_rm, stride_rn,
                         rows, cols,
                         BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)

    s = tl.zeros([BLOCK_ROWS], tl.float32)
    for c in range(0, cols, BLOCK_COLS):
        rn = c + tl.arange(0, BLOCK_COLS)
        mask2d = (rm[:, None] < rows) & (rn[None, :] < cols)
        ptrs = x_ptr + rm[:, None] * stride_rm + rn[None, :] * stride_rn
        xv = tl.load(ptrs, mask=mask2d, other=0.0)
        s += tl.sum(xv, axis=1)

    mean = s / cols
    mask_out = rm < rows
    tl.store(out_ptr + rm, mean, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            rows, cols = N, M
            stride_rm, stride_rn = 1, M
        else:
            rows, cols = M, N
            stride_rm, stride_rn = N, 1
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_ROWS = 16
        BLOCK_COLS = 16
        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _softmax_mean_kernel[grid](
            x, out, stride_rm, stride_rn, rows, cols,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
