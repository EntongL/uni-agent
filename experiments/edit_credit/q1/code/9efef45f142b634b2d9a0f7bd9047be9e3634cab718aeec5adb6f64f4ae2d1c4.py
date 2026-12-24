import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    total = tl.zeros((), dtype=tl.float32)
    for off in tl.range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < N
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        total += tl.sum(v)
    out = total / N + tl.load(Mean).to(tl.float32)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        x2d = x.reshape(B, C * H * W)
        N = C * H * W
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (B,)
        _flatten_mean_kernel[grid](x2d, self.mean, out, N, BLOCK=BLOCK)
        return out
