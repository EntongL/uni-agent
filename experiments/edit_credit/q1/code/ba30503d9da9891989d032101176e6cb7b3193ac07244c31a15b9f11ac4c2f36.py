import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    mean = tl.sum(r, axis=0) / N
    d = r - mean
    var = tl.sum(d * d, axis=0) / N
    std = tl.sqrt(var)
    tl.store(Out + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.relu = nn.ReLU()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
