import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_bias_kernel(x_ptr, bias_ptr, out_ptr, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    tile = pid * BLOCK_SIZE
    offs = tile + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(x_ptr + offs, mask=mask)
    # bias is (1, H, W); broadcast over batch by using flat HW index
    b = tl.load(bias_ptr + (offs % HW), mask=mask)
    res = tl.cos(x) + b
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        H = x.shape[-2]
        W = x.shape[-1]
        HW = H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(HW, BLOCK_SIZE),)
        _cos_bias_kernel[grid](x, self.bias[0], out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
