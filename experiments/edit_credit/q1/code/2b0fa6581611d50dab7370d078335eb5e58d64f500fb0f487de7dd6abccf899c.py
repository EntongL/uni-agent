import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out,
                         COLS,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * COLS
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, COLS, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < COLS
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
    m = tl.load(Mean)
    res = total / COLS + m
    tl.store(Out + row, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        mean_dim = self.mean_dim
        shape = x.shape
        if mean_dim == 0:
            out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
            cols = 1
            for s in shape[1:]:
                cols *= s
            BLOCK_SIZE = 1024
            _flatten_mean_kernel[(x.shape[0],)](
                x, self.mean, out, cols, BLOCK_SIZE=BLOCK_SIZE)
        else:
            if mean_dim > 0:
                x = x.movedim(mean_dim, 1).contiguous()
            n_outer = 1
            for s in shape[:mean_dim]:
                n_outer *= s
            cols = 1
            for s in shape[mean_dim + 1:]:
                cols *= s
            out = torch.empty(n_outer, dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 1024
            _flatten_mean_kernel[(n_outer,)](
                x, self.mean, out, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
