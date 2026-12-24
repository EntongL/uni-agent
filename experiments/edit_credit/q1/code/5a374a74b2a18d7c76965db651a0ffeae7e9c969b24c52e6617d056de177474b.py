import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    hw = tl.arange(0, BLOCK_SIZE)
    offs = pid * HW + hw
    mask = hw < HW
    x = tl.load(x_ptr + offs, mask=mask)

    # HARDSIGMOID: clamp(x, -1, 2) then 0.2 * clamp + 0.5
    xc = tl.clamp(x, -1.0, 2.0)
    y = 0.2 * xc + 0.5

    total = tl.sum(y, axis=0)
    mean = total / HW
    tl.store(out_ptr + pid, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(HW)
        _hardsigmoid_mean_kernel[(B * C,)](x, out, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
