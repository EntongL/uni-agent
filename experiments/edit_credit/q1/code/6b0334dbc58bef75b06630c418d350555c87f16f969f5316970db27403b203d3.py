import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    X,
    OUT,
    HW,
    C,
    C_HW,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid, total, npg):
        g = start + tl.arange(0, BLOCK)
        mask = g < total
        hw = g % HW
        c = (g // HW) % C
        b = g // C_HW
        in_off = b * C_HW + c * HW + hw
        x = tl.load(X + in_off, mask=mask, other=0.0)
        sq = x * x
        out_off = b * (2 * C_HW) + c * HW + hw
        tl.store(OUT + out_off, sq, mask=mask)
        tl.store(OUT + out_off + C_HW, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        C_HW = C * HW
        out = torch.empty((B, 2 * C, H, W), device=x.device, dtype=x.dtype)
        total = B * C_HW
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x,
            out,
            HW,
            C,
            C_HW,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
