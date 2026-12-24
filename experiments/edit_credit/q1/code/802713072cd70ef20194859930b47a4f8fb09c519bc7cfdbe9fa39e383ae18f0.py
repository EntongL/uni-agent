import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, Cx, H, W, C1, C2, divisor,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    CxHW = Cx * H * W
    C1HW = C1 * H * W
    C2HW = C2 * H * W

    off = pid * BLK + tl.arange(0, BLK)
    total = (Cx + C1 + C2) * H * W
    mask = off < total

    # segment 1: x / divisor
    idx1 = off % CxHW
    in1 = idx1 < CxHW
    b1 = (off // CxHW).to(tl.int32)
    c1 = (idx1 // (H * W)).to(tl.int32)
    hw1 = (idx1 % (H * W)).to(tl.int32)
    x_val = tl.load(x_ptr + b1 * CxHW + c1 * H * W + hw1, mask=mask & in1)
    x_val = x_val / divisor

    # segment 2: tensor1 expanded (batch b1, channel c1 % C1, spatial hw1)
    idx2 = off - CxHW
    in2 = (idx2 >= 0) & (idx2 < C1HW)
    b2 = (off // C1HW).to(tl.int32)
    c2 = (idx2 // (H * W)).to(tl.int32)
    hw2 = (idx2 % (H * W)).to(tl.int32)
    t1_val = tl.load(t1_ptr + c2 * H * W + hw2, mask=mask & in2)

    # segment 3: tensor2 expanded
    idx3 = off - CxHW - C1HW
    in3 = (idx3 >= 0) & (idx3 < C2HW)
    b3 = (off // C2HW).to(tl.int32)
    c3 = (idx3 // (H * W)).to(tl.int32)
    hw3 = (idx3 % (H * W)).to(tl.int32)
    t2_val = tl.load(t2_ptr + c3 * H * W + hw3, mask=mask & in3)

    val = tl.where(in1, x_val, 0.0)
    val = tl.where(in2, t1_val, val)
    val = tl.where(in3, t2_val, val)

    tl.store(out_ptr + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cx, H, W = x.shape
        C1 = self.channels - Cx
        C2 = self.channels - Cx - C1
        out = torch.empty((B, Cx + C1 + C2, H, W), device=x.device, dtype=x.dtype)
        total = (Cx + C1 + C2) * H * W
        BLK = 1024
        grid = (triton.cdiv(total, BLK),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, Cx, H, W, C1, C2, self.divisor,
            BLK=BLK,
        )
        return out
