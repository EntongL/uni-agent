import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    m = tl.load(Mean)
    tl.store(Out + pid, s / N + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        N = C * H * W
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _flatten_mean_kernel[(B,)](x, self.mean, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
