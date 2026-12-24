import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(x_ptr, out_ptr, HW, C: tl.constexpr, R: tl.constexpr):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    x_base = x_ptr + b * C * HW + hw
    c = tl.arange(0, C)
    mask = c < R
    x = tl.load(x_base + c * HW, mask=mask, other=0.0)
    mean = tl.sum(x) / C
    var = tl.sum((x - mean) * (x - mean)) / (C - 1)
    out = var + x
    tl.store(out_ptr + b * C * HW + hw + c * HW, out, mask=mask)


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
        grid = (B, HW)
        _addcmul_kernel[grid](x, out, HW, C=C, R=R)
        return out
