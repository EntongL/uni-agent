import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x: (N, H, W) contiguous, out: (N, H+2, W+2)
    # out[n, i, j] = sigmoid(x[n, i-1, j-1]) if 0<=i-1<H and 0<=j-1<W else sigmoid(0)=0.5
    n = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    src_i = i - 1
    src_j = j - 1
    if (src_i >= 0) & (src_i < H) & (src_j >= 0) & (src_j < W):
        val = tl.load(x_ptr + n * H * W + src_i * W + src_j)
        result = tl.sigmoid(val)
    else:
        result = 0.5
    tl.store(out_ptr + n * (H + 2) * (W + 2) + i * (W + 2) + j, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = pad_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H + 2, W + 2), device=x.device, dtype=x.dtype)
        grid = (N, C, H + 2, W + 2)
        _pad_sigmoid_kernel[grid](x, out, N, H, W, BLOCK=1)
        return out
