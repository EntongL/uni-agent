import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    mean = tl.sum(xr, axis=0) / n_cols
    var = tl.sum(xr * xr, axis=0) / n_cols - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    out_ptr = out_ptr + row
    tl.store(out_ptr, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, n_cols = x.shape
        out = torch.empty((batch_size, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _relu_std_kernel[(batch_size,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
