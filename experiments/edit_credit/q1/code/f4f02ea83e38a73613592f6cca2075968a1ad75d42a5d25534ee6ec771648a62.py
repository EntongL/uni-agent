import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, OUT, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(X + row * in_features + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, axis=0) / in_features
    d = x - mean
    var = tl.sum(d * d, axis=0) / in_features
    std = tl.sqrt(var)
    tl.store(OUT + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(self.in_features)
        _relu_std_kernel[(batch_size,)](x, out, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
