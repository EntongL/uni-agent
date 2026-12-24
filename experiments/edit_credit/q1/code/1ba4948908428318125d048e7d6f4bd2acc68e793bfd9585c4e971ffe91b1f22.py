import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Out, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * in_features

    acc_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_sum2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, in_features, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < in_features, other=0.0).to(tl.float32)
        x = tl.maximum(x, 0.0)
        acc_sum += x
        acc_sum2 += x * x

    mean = tl.sum(acc_sum) / in_features
    m2 = tl.sum(acc_sum2) / in_features
    var = m2 - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))

    tl.store(Out + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B = x.shape[0]
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(self.in_features, 1))
        _relu_std_kernel[(B,)](x, out, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
