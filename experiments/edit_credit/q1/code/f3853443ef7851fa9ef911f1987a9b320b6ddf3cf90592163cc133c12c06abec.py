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
        ndim = x.dim()

        # Reproduce flatten(x).mean(dim=mean_dim): permute so that mean_dim
        # becomes axis 1, then average over all axes >= 1 (the flattened tail).
        if mean_dim == 0:
            rows = 1
            cols = x.numel()
            out = torch.empty((), dtype=x.dtype, device=x.device)
        else:
            if mean_dim > 1:
                perm = [0] + list(range(2, mean_dim)) + [1] + list(range(mean_dim + 1, ndim))
                x = x.permute(perm).contiguous()
            rows = x.shape[0]
            cols = 1
            for s in x.shape[1:]:
                cols *= s
            out = torch.empty(rows, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        _flatten_mean_kernel[(rows,)](
            x, self.mean, out, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
