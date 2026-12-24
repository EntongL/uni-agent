import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # ReLU
    n = in_features.to(tl.float32)
    mean = tl.sum(x, 0) / n
    xc = x - mean
    var = tl.sum(xc * xc, 0) / n
    std = tl.sqrt(var)
    tl.store(out_ptr + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty((batch_size, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(in_features)
        _relu_std_kernel[(batch_size,)](x, out, in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
