import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr,
                         B, C, HW, NROW,
                         BLOCK_HW: tl.constexpr,
                         scale):
    # axis 1: channel c in [0, C)
    # axis 0: fixed 256 programs, loop over (b, c0) rows of length HW
    c = tl.program_id(1)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for idx in tl.range(pid, NROW, nprog):
        b = idx // HW
        c0 = idx % HW
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < HW

        m = tl.full([BLOCK_HW], float('-inf'), tl.float32)
        for s in range(0, C):
            v = tl.load(x_ptr + (b * C + s) * HW + c0 + offs, mask=mask, other=float('-inf'))
            m = tl.maximum(m, v)

        base = (b * C + c) * HW + c0
        x = tl.load(x_ptr + base + offs, mask=mask)
        r = x * scale * m
        tl.store(out_ptr + base + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        NROW = B * HW
        scale = float(self.scaling_factor)
        out = torch.empty_like(x)
        BLOCK_HW = 256
        grid = (256, C)
        _max_multiply_kernel[grid](x, out, B, C, HW, NROW, BLOCK_HW, scale)
        return out
