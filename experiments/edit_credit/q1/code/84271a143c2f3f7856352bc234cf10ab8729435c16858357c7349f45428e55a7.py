import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # relu
    # std along dim, unbiased=False
    mean = tl.sum(x, axis=0) / in_features
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / in_features
    std = tl.sqrt(var)
    tl.store(out_ptr + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        BLOCK = 128
        _relu_std_kernel[(x.shape[0],)](x, out, self.in_features, BLOCK=BLOCK)
        return out
