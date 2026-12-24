import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    x_ptr_stride, t1_ptr_stride, t2_ptr_stride, out_ptr_stride,
    HW,
    C, C1, C2, C3,
    DIVISOR,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid * BLOCK
    off = tile + tl.arange(0, BLOCK)
    mask = off < HW

    b = off // HW
    h = off % HW

    # which segment (0, 1, 2) along channel dim
    out_off = off * C3
    c3 = out_off % C3
    c2 = (out_off // C3) % C2
    c1 = (out_off // (C3 * C2)) % C1
    b_idx = out_off // (C3 * C2 * C1)

    # segment selection
    seg = (c2 >= C2) + (c1 >= C1)

    x_val = tl.load(X + b_idx * x_ptr_stride + c1 * HW + h, mask=mask)
    t1_val = tl.load(T1 + (c1 - C1) * t1_ptr_stride, mask=mask)
    t2_val = tl.load(T2 + (c2 - C2) * t2_ptr_stride, mask=mask)

    val = tl.where(seg == 0, x_val / DIVISOR,
                   tl.where(seg == 1, t1_val, t2_val))

    tl.store(OUT + out_off + c3, val, mask=mask)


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

        x_ptr_stride = C1 * HW
        t1_ptr_stride = HW
        t2_ptr_stride = HW
        out_ptr_stride = C * HW

        BLOCK = 256
        total = B * C * HW
        grid = (triton.cdiv(total, BLOCK),)

        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            x_ptr_stride, t1_ptr_stride, t2_ptr_stride, out_ptr_stride,
            HW,
            C, C1, C2, C3,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
