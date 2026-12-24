import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mean_kernel(x_ptr, out_ptr, in_features, height, width, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # each program handles one (batch, h, w) output element
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // width
    w = hw % width
    total = 0.0
    for i in range(0, in_features):
        ptr = x_ptr + ((b * in_features + i) * height + h) * width + w
        total += tl.maximum(tl.load(ptr), 0.0)
    out_ptr + (b * height + h) * width + w = total / in_features


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        batch_size, in_features, height, width = x.shape
        out = torch.empty((batch_size, 1, height, width), device=x.device, dtype=x.dtype)
        grid = (batch_size, height * width)
        _relu_mean_kernel[grid](x, out, in_features, height, width, BLOCK_H=1, BLOCK_W=1)
        return out
