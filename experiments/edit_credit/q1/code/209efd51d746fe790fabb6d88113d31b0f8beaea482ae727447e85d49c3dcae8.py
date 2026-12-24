import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    Cx, H, W, C1, C2, divisor,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    CxHW = Cx * HW
    C1HW = C1 * HW
    C2HW = C2 * HW
    total = CxHW + C1HW + C2HW

    off = pid * BLK + tl.arange(0, BLK)
    mask = off < total

    # Segment 1: x / divisor
    in1 = off < CxHW
    idx1 = off % CxHW
    b1 = (off // CxHW).to(tl.int32)
    c1 = (idx1 // HW).to(tl.int32)
    hw1 = (idx1 % HW).to(tl.int32)
    x_val = tl.load(x_ptr + b1 * CxHW + c1 * HW + hw1, mask=mask & in1, other=0.0)
    x_val = x_val / divisor

    # Segment 2: tensor1 broadcast (channel c, spatial hw, all batches)
    in2 = (off >= CxHW) & (off < CxHW + C1HW)
    idx2 = off - CxHW
    b2 = (off // C1HW).to(tl.int32)
    c2 = (idx2 // HW).to(tl.int32)
    hw2 = (idx2 % HW).to(tl.int32)
    t1_val = tl.load(t1_ptr + c2 * HW + hw2, mask=mask & in2, other=0.0)

    # Segment 3: tensor2 broadcast
    in3 = off >= (CxHW + C1HW)
    idx3 = off - CxHW - C1HW
    b3 = (off // C2HW).to(tl.int32)
    c3 = (idx3 // HW).to(tl.int32)
    hw3 = (idx3 % HW).to(tl.int32)
    t2_val = tl.load(t2_ptr + c3 * HW + hw3, mask=mask & in3, other=0.0)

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
        _div_cat_kernel[(triton.cdiv(total, BLK),)](
            x, self.tensor1, self.tensor2, out,
            Cx, H, W, C1, C2, self.divisor,
            BLK=BLK,
        )
        return out
