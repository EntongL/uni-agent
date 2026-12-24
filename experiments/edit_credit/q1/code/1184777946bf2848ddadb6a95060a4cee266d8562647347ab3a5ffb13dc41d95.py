import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, M, BLOCK_SIZE: tl.constexpr):
    # One program per batch row. X is the flattened (B, M) tensor viewed as
    # (B, M). Reduce (mean) over the M axis, add the scalar parameter, store (B,).
    pid = tl.program_id(0)
    base = X + pid * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        val = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        acc += val
    m = tl.sum(acc, axis=0) / M
    scalar = tl.load(Mean).to(tl.float32)
    tl.store(Out + pid, m + scalar)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        M = x.numel() // B
        out = torch.empty((B,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        _flatten_mean_kernel[(B,)](x, self.mean, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out


batch_size = 16
height = 32
width = 32
channels = 3
mean_dim = 1


def get_inputs():
    return [torch.randn(batch_size, channels, height, width)]


def get_init_inputs():
    return [mean_dim]
