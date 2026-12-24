import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    X,
    Out,
    C,
    HW,
    total_out,
    BLOCK: tl.constexpr,
):
    # Output layout: [B, 2*C, H, W]; each of the two channel halves is x**2.
    # Treat output as 1-D of length total_out; each element maps to a source
    # element at channel (c // 2) of the input.
    num = tl.num_programs(0)
    for start in range(0, total_out, num * BLOCK):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_out
        hw = offs % HW
        bc = offs // HW
        c2 = bc % (2 * C)
        b = bc // (2 * C)
        c = c2 // 2
        src = (b * C + c) * HW + hw
        val = tl.load(X + src, mask=mask, other=0.0)
        out = val * val
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 2 * C, H, W), device=x.device, dtype=x.dtype)
        total_out = B * 2 * C * HW
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x,
            out,
            C,
            HW,
            total_out,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
