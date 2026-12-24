import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Out,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N
    base = X + pid * N
    vals = tl.load(base + offs_n, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    mean = tl.sum(vals, axis=0) / N
    centered = vals - mean
    var = tl.sum(centered * centered, axis=0) / N
    std = tl.sqrt(var)
    out_base = Out + pid
    tl.store(out_base, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
