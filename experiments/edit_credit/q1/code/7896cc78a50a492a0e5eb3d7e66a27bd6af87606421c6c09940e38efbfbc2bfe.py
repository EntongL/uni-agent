import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr,
                         B, C, HW,
                         BLOCK_C: tl.constexpr,
                         BLOCK_HW: tl.constexpr,
                         scale):
    # x / out layout (B, C, HW) contiguous.
    # x_max[b, hw] = max over c of x[b, c, hw]   (dim=1 reduction, keepdim broadcast)
    # out[b, c, hw] = x[b, c, hw] * scale * x_max[b, hw]
    # one program handles a (b, hw-block) tile of size BLOCK_HW across all C channels
    pid = tl.program_id(0)
    b = tl.program_id(1)

    hw = pid * BLOCK_HW
    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    c_mask = offs_c < C

    # gather tile [BLOCK_C, BLOCK_HW]: value x[b, c, hw + offs_hw]
    ptrs = x_ptr + b * (C * HW) + offs_c[:, None] * HW + (hw + offs_hw)[None, :]
    c2d = tl.load(ptrs, mask=c_mask[:, None], other=float('-inf'))
    x_max = tl.max(c2d, axis=0)  # [BLOCK_HW]

    # out tile for all channels at this (b, hw-block)
    base = b * (C * HW) + hw
    optrs = out_ptr + base + offs_c[:, None] * HW + offs_hw[None, :]
    x2d = tl.load(optrs, mask=c_mask[:, None])
    r = x2d * scale * x_max[None, :]
    tl.store(optrs, r, mask=c_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        scale = float(self.scaling_factor)
        out = torch.empty_like(x)
        BLOCK_C = 8
        BLOCK_HW = 256
        grid = (HW // BLOCK_HW, B)
        _max_multiply_kernel[grid](x, out, B, C, HW, BLOCK_C, BLOCK_HW, scale)
        return out
