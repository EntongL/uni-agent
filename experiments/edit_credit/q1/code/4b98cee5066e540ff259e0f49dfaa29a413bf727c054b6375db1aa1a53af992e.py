import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, 0) / N
    diff = x - mean
    var = tl.sum(diff * diff, 0) / N
    std = tl.sqrt(var)
    tl.store(OUT + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.relu = nn.ReLU()
        self.fc = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch_size, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(batch_size,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
