import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Out, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, axis=0) / N
    d = x - mean
    var = tl.sum(d * d, axis=0) / N
    std = tl.sqrt(var)
    tl.store(Out + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.relu = nn.ReLU()
        self.fc = nn.Linear(in_features, out_features)
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(x)
        B, N = x.shape
        out = torch.empty(B, 1, device=x.device, dtype=x.dtype)
        _relu_std_kernel[(B,)](x, out, N=N, BLOCK_SIZE=triton.next_power_of_2(N))
        return out
