import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * HW

    x = tl.load(base + tl.arange(0, BLOCK_SIZE))
    # hardsigmoid: clamp(x/6 + 0.5) to [0,1]
    y = x * (1.0 / 6.0) + 0.5
    y = tl.maximum(tl.minimum(y, 1.0), 0.0)
    s = tl.sum(y)
    tl.store(out_ptr + row, s / HW)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, C), dtype=x.dtype, device=x.device)
        _hardsigmoid_mean_kernel[(N * C,)](x, out, HW, BLOCK_SIZE=HW)
        return out
