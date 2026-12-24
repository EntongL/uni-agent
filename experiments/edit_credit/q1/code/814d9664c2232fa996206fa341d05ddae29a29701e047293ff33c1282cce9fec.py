import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, ROWS, N,
                            BLOCK_ROWS: tl.constexpr, BLOCK_N: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_ROWS
    for r in tl.range(0, ROWS, BLOCK_ROWS):
        rows = row0 + r + tl.arange(0, BLOCK_ROWS)
        cols = tl.arange(0, BLOCK_N)
        row_mask = rows < ROWS
        col_mask = cols < N
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(X + rows[:, None] * N + cols[None, :],
                    mask=mask, other=float('-inf'))
        xmax = tl.max(x, axis=1)
        x = x - xmax[:, None]
        ex = tl.exp(x)
        s = tl.sum(ex, axis=1)
        logsoftmax = x - tl.log(s)[:, None]
        out = tl.math.tanh(logsoftmax)
        tl.store(Out + rows[:, None] * N + cols[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        N = shape[-1]
        rows = x.numel() // N
        x2d = x.reshape(rows, N)
        out2d = out.reshape(rows, N)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_ROWS = 8
        grid = ((rows + BLOCK_ROWS - 1) // BLOCK_ROWS,)
        _logsoftmax_tanh_kernel[grid](
            x2d, out2d, rows, N,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_N=BLOCK_N
        )
        return out
