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
    HW, C1, C2, C, total,
    DIVISOR,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total

    # out layout (b, c, h): h inner, c mid, b outer
    h = off % HW
    c = (off // HW) % C
    b = off // (HW * C)

    x_c = c % C1
    t1_c = c - C1
    t2_c = c - C2 - C1

    x_val = tl.load(X + b.to(tl.int64) * x_stride_b + x_c.to(tl.int64) * x_stride_c + h, mask=mask)
    t1_val = tl.load(T1 + t1_c.to(tl.int64) * t1_stride_c, mask=mask)
    t2_val = tl.load(T2 + t2_c.to(tl.int64) * t2_stride_c, mask=mask)

    seg0 = c < C1
    seg1 = (c >= C1) & (c < C2 + C1)

    val = tl.where(seg0, x_val / DIVISOR,
                   tl.where(seg1, t1_val, t2_val))

    tl.store(OUT + b.to(tl.int64) * out_stride_b + c.to(tl.int64) * out_stride_c + h, val, mask=mask)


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
        total = B * C * HW
        grid = (triton.cdiv(total, BLOCK),)

        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            x_stride_b, x_stride_c,
            t1_stride_c, t2_stride_c,
            out_stride_b, out_stride_c,
            HW, C1, C2, C, total,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
