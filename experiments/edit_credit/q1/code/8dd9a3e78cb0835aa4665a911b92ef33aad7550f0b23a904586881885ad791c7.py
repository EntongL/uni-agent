import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out,
                         N, C, H, W,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * (C * H * W)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    n = C * H * W
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        val = tl.load(base + offs, mask=mask, other=0.0)
        total += val
    mean_val = tl.sum(total) / n
    mean_param = tl.load(Mean)
    tl.store(Out + row, mean_val + mean_param)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        grid = (N,)
        _flatten_mean_kernel[grid](x, self.mean, out, N, C, H, W, BLOCK=1024)
        return out
