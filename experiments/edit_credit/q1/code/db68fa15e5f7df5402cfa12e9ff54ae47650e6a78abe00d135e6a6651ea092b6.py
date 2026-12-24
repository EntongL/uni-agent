import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(x_ptr, out_ptr, HW, C: tl.constexpr, R: tl.constexpr,
                    BT: tl.constexpr, MAXP: tl.constexpr):
    pid = tl.program_id(0)
    p = tl.minimum(pid, MAXP - 1)
    b = p // HW
    base = b * C * HW
    c = tl.arange(0, R)
    cmask = c < C
    for t in range(0, HW, BT):
        hw = t + tl.arange(0, BT)
        m = hw < HW
        pm = m[:, None] & cmask[None, :]
        x = tl.load(x_ptr + base + hw[:, None] + c[None, :] * HW, mask=pm, other=0.0)
        mean = tl.sum(x, 1) / C
        var = tl.sum((x - mean[:, None]) * (x - mean[:, None]), 1) / (C - 1)
        out = var[:, None] + x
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
        nprog = B * ((HW + BT - 1) // BT)
        MAXP = triton.next_power_of_2(nprog)
        grid = (MAXP,)
        _addcmul_kernel[grid](x, out, HW, C=C, R=R, BT=BT, MAXP=MAXP)
        return out
