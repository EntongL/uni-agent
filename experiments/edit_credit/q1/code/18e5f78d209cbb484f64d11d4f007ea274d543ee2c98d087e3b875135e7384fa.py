import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, M, H, BLOCK_M: tl.constexpr):
    # Each program handles one (batch, height) row of length M (dim=1)
    bh = tl.program_id(0)
    b = bh // H
    h = bh % H
    base = (b * M + h) * M  # offset to start of this row in flattened (M*H) plane

    x_row = X + base
    y_row = Y + base
    o_row = Out + base

    # Pass 1: max over the row (dim=1, size M)
    x_max = tl.full([1], float('-inf'), dtype=tl.float32)
    y_max = tl.full([1], float('-inf'), dtype=tl.float32)
    for start in range(0, M, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < M
        xv = tl.load(x_row + cols, mask=mask, other=float('-inf'))
        yv = tl.load(y_row + cols, mask=mask, other=float('-inf'))
        x_max = tl.maximum(x_max, tl.max(xv))
        y_max = tl.maximum(y_max, tl.max(yv))

    # Pass 2: sumexp
    x_sumexp = tl.zeros([1], dtype=tl.float32)
    y_sumexp = tl.zeros([1], dtype=tl.float32)
    for start in range(0, M, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < M
        xv = tl.load(x_row + cols, mask=mask, other=float('-inf'))
        yv = tl.load(y_row + cols, mask=mask, other=float('-inf'))
        x_sumexp += tl.sum(tl.exp(xv - x_max))
        y_sumexp += tl.sum(tl.exp(yv - y_max))

    x_log_denom = tl.log(x_sumexp) + x_max
    y_log_denom = tl.log(y_sumexp) + y_max

    # Pass 3: log_softmax and compare
    for start in range(0, M, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < M
        xv = tl.load(x_row + cols, mask=mask, other=0.0)
        yv = tl.load(y_row + cols, mask=mask, other=0.0)
        x_ls = xv - x_log_denom
        y_ls = yv - y_log_denom
        eq = (x_ls == y_ls).to(tl.float32)
        tl.store(o_row + cols, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        B, M, H = x.shape[0], x.shape[1], x.shape[2]
        grid = (B * H,)
        _logsoftmax_eq_kernel[grid](x, y, out, M, H, BLOCK_M=256)
        return out
