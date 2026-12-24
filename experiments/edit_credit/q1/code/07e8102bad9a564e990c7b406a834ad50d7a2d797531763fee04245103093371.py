import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out,
                         ROWS, COLS,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * COLS
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    total = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, COLS, BLOCK_SIZE):
        ptr = base + start + offs
        x = tl.load(ptr, mask=(start + offs) < COLS, other=0.0)
        total += x
    m = tl.sum(total) / COLS
    bias = tl.load(Mean)
    tl.store(Out + row, m + bias)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(orig_shape[0], -1)
        rows, cols = x.shape
        out = torch.empty((rows,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = min(triton.next_power_of_2(cols), 1024)
        _flatten_mean_kernel[(rows,)](
            x, self.mean, out,
            rows, cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
