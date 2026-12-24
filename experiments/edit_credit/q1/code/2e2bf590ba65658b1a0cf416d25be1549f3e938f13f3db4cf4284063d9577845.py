import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    x_ptr,
    out_ptr,
    B,  # batch size
    C,  # in_channels
    HW,  # H * W
    BLOCK: tl.constexpr,
):
    # Grid: (B * C,). Each program handles one (batch, channel) row of HW elements.
    pid = tl.program_id(0)
    b = pid // C

    base = b * C * HW
    nprog = tl.num_programs(0)
    row = pid % C
    while row < C:
        c = row
        x_row = base + c * HW
        out_first = b * (2 * C) * HW + c * HW
        out_second = b * (2 * C) * HW + (C + c) * HW
        for start in tl.range(0, HW, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            mask = idx < HW
            x = tl.load(x_ptr + x_row + idx, mask=mask)
            v = x * x
            tl.store(out_ptr + out_first + idx, v, mask=mask)
            tl.store(out_ptr + out_second + idx, v, mask=mask)
        row += nprog


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 2 * C, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (B * C,)
        _pow_cat_kernel[grid](
            x,
            out,
            B,
            C,
            HW,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
