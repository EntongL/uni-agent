import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(x_ptr, out_ptr, HW, C: tl.constexpr, R: tl.constexpr,
                    BT: tl.constexpr):
    pid = tl.program_id(0)
    HWCH = tl.cdiv(HW, BT)
    b = pid // HWCH
    chunk = pid % HWCH
    base = b * C * HW
    c = tl.arange(0, R)
    cmask = c < C
    hw = chunk * BT + tl.arange(0, BT)
    hwmask = hw < HW
    pm = hwmask[:, None] & cmask[None, :]
    x = tl.load(x_ptr + base + hw[:, None] + c[None, :] * HW, mask=pm)
    xc = tl.where(cmask[None, :], x, 0.0)
    mean = tl.sum(xc, 1) / C
    diff = tl.where(cmask[None, :], xc - mean[:, None], 0.0)
    var = tl.sum(diff * diff, 1) / (C - 1)
    out = tl.where(cmask[None, :], var[:, None] + xc, 0.0)
    tl.store(out_ptr + base + hw[:, None] + c[None, :] * HW, out, mask=pm)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        R = triton.next_power_of_2(C)
        BT = 256
        grid = (B * ((HW + BT - 1) // BT),)
        _addcmul_kernel[grid](x, out, HW, C=C, R=R, BT=BT)
        return out
