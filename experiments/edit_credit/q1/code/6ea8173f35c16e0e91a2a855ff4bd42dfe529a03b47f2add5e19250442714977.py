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
    base = x_ptr + rm[:, None] * stride_rm

    # numerically-stable row max over the full reduce dim
    m = tl.full([BLOCK_ROWS], float('-inf'), tl.float32)
    for c in range(0, cols, BLOCK_COLS):
        rn = c + tl.arange(0, BLOCK_COLS)
        mask = rn[None, :] < cols
        xv = tl.load(base + rn[None, :] * stride_rn, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(xv, axis=1))

    # sum of exp(x - rowmax) over the full reduce dim
    s = tl.zeros([BLOCK_ROWS], tl.float32)
    for c in range(0, cols, BLOCK_COLS):
        rn = c + tl.arange(0, BLOCK_COLS)
        mask = rn[None, :] < cols
        xv = tl.load(base + rn[None, :] * stride_rn, mask=mask, other=float('-inf'))
        s += tl.sum(tl.exp(xv - m[:, None]), axis=1)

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
            # softmax/mean along dim 0 -> reduce over cols = M, output size N
            rows, cols = N, M
            stride_rm, stride_rn = 1, M
        else:
            # softmax/mean along dim 1 -> reduce over cols = N, output size M
            rows, cols = M, N
            stride_rm, stride_rn = N, 1
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_ROWS = 32
        BLOCK_COLS = 16
        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _softmax_mean_kernel[grid](
            x, out, stride_rm, stride_rn, rows, cols,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS,
        )
        return out
