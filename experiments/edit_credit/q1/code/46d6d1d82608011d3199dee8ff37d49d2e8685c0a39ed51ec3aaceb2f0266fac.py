import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Y, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(X + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    mean = tl.sum(xr, 0) / in_features
    d = xr - mean
    var = tl.sum(d * d, 0) / in_features
    std = tl.sqrt(var)
    tl.store(Y + pid, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous()
        B, F = x2.shape
        y = torch.empty((B, 1), dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = triton.next_power_of_2(F)
        _relu_std_kernel[(B,)](x2, y, F, BLOCK_SIZE=BLOCK_SIZE)
        return y
