import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_erf_kernel(X, W, OUT, HW, BLOCK_SIZE: tl.constexpr):
    # One program handles one channel's contiguous HW slice.
    c = tl.program_id(0)
    pid = tl.program_id(1)
    base = c * HW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask)
    w = tl.load(W + c)
    y = tl.where(x > 0, x, w * x)
    y = tl.math.erf(y)
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels
        # Match nn.PReLU(num_channels) default weight init (constant 0.25).
        self.weight = nn.Parameter(torch.full((num_channels,), 0.25))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (C, triton.cdiv(HW, BLOCK_SIZE))
        _prelu_erf_kernel[grid](x, self.weight, out, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
