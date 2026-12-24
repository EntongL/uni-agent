import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, C_in, C1, C2, C_out,
    H, W, HW,
    divisor,
    BH: tl.constexpr, BC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    pid_c = tl.program_id(2)

    r = tl.arange(0, BH)
    cc = tl.arange(0, BC)
    hw = pid_hw * BH + r
    c = pid_c * BC + cc

    hw_m = hw < HW
    c_m = c < C_out
    m2d = hw_m[:, None] & c_m[None, :]

    # region 0: c in [0, C_in) -> x / divisor
    m0 = m2d & (c[None, :] < C_in)
    x_off = (pid_b * C_in + c[None, :]) * HW + hw[:, None]
    val0 = tl.load(x_ptr + x_off, mask=m0, other=0.0)
    out0 = val0 * (1.0 / divisor)

    # region 1: c in [C_in, C_in+C1) -> tensor1 broadcast
    m1 = m2d & (c[None, :] >= C_in) & (c[None, :] < C_in + C1)
    c1 = (c[None, :] - C_in)
    val1 = tl.load(t1_ptr + c1, mask=m1, other=0.0)
    out1 = val1

    # region 2: c in [C_in+C1, C_out) -> tensor2 broadcast
    m2 = m2d & (c[None, :] >= C_in + C1)
    c2 = (c[None, :] - C_in - C1)
    val2 = tl.load(t2_ptr + c2, mask=m2, other=0.0)
    out2 = val2

    out = tl.where(m0, out0, 0.0)
    out = tl.where(m1, out1, out)
    out = tl.where(m2, out2, out)

    out_off = (pid_b * C_out + c[None, :]) * HW + hw[:, None]
    tl.store(out_ptr + out_off, out, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        HW = H * W
        C1 = self.tensor1.shape[0]
        C2 = self.tensor2.shape[0]
        C_out = C_in + C1 + C2
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        BH = 128
        BC = 128
        grid = (B, triton.cdiv(HW, BH), triton.cdiv(C_out, BC))
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C_in, C1, C2, C_out,
            H, W, HW,
            self.divisor,
            BH=BH, BC=BC,
        )
        return out
