import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_leaky_kernel(X, OUT,
                         CHW, HW,
                         slope,
                         C: tl.constexpr,
                         BLOCK_HW: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_base = pid_hw * BLOCK_HW
    rhw = tl.arange(0, BLOCK_HW)
    hw_off = hw_base + rhw
    hw_mask = hw_off < HW

    rc = tl.arange(0, C)
    # 2D offsets: (C, BLOCK_HW) -> index n*CHW + c*HW + hw
    offs2d = pid_n * CHW + rc[:, None] * HW + hw_off[None, :]
    mask2d = hw_mask[None, :]
    vals = tl.load(X + offs2d, mask=mask2d, other=0.0)

    # inclusive cumsum along axis 0 (channel dim, size C small)
    # out[c] = sum_{k<=c} vals[k]
    # use static unroll
    run = tl.zeros((BLOCK_HW,), dtype=vals.dtype)
    for c in tl.static_range(C):
        vc = tl.sum(tl.where(rc[:, None] == c, vals, 0.0), axis=0)
        run += vc
        y = tl.where(run > 0, run, run * slope)
        tl.store(OUT + pid_n * CHW + c * HW + hw_off, y, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, leaky_relu_slope):
        super().__init__()
        self.input_channels = input_channels
        self.leaky_relu_slope = leaky_relu_slope

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        CHW = C * HW
        out = torch.empty_like(x)
        BLOCK_HW = 128
        grid = (N, triton.cdiv(HW, BLOCK_HW))
        _cumsum_leaky_kernel[grid](x, out, CHW, HW,
                                   self.leaky_relu_slope,
                                   C=C, BLOCK_HW=BLOCK_HW)
        return out
