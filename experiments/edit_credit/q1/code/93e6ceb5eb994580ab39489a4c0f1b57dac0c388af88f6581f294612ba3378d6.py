import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    x_stride_b, x_stride_c,
    t1_stride_c, t2_stride_c,
    out_stride_b, out_stride_c,
    HW, C1, C2, C,
    DIVISOR,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    tile = pid * BLOCK
    h = tile + tl.arange(0, BLOCK)
    mask = h < HW

    # load the x slice for this (b, h) across all C1 channels: contiguous
    x_off = b.to(tl.int64) * x_stride_b + h
    x = tl.load(X + x_off + tl.arange(0, C1).to(tl.int64) * x_stride_c, mask=mask)

    t1 = tl.load(T1 + tl.arange(0, C1).to(tl.int64) * t1_stride_c, mask=mask)
    t2 = tl.load(T2 + tl.arange(0, C1).to(tl.int64) * t2_stride_c, mask=mask)

    # output for this (b, h): C consecutive channels -> C*HW contiguous
    out_off = b.to(tl.int64) * out_stride_b + h
    out_base = OUT + out_off

    tl.store(out_base + tl.arange(0, C1).to(tl.int64) * out_stride_c, x / DIVISOR, mask=mask)
    tl.store(out_base + (C1 + tl.arange(0, C1).to(tl.int64)) * out_stride_c, t1, mask=mask)
    tl.store(out_base + (C2 + C1 + tl.arange(0, C1).to(tl.int64)) * out_stride_c, t2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C1, H, W = x.shape
        C3 = H * W
        C2 = self.channels - C1
        C = 3 * C1
        HW = H * W

        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)

        x_stride_b = C1 * HW
        x_stride_c = HW
        t1_stride_c = HW
        t2_stride_c = HW
        out_stride_b = C * HW
        out_stride_c = HW

        BLOCK = 256
        grid = (triton.cdiv(HW, BLOCK), B)

        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            x_stride_b, x_stride_c,
            t1_stride_c, t2_stride_c,
            out_stride_b, out_stride_c,
            HW, C1, C2, C,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
