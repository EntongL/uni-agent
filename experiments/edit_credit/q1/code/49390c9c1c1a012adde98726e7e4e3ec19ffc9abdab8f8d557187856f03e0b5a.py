import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_prelu_kernel(x_ptr, w_ptr, out_ptr,
                      C, H, W, HW,
                      max_value,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // HW
    r = pid % HW
    offs = c * HW + r + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < HW
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + c)
    y = tl.maximum(x, max_value)
    y = tl.where(y > 0, y, w * y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super().__init__()
        self.prelu = nn.PReLU(channel_num, init=negative_slope)
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[1]
        HW = 1
        for d in shape[2:]:
            HW *= d
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _max_prelu_kernel[(C * HW,)](
            x, self.prelu.weight, out,
            C, HW, HW, HW,
            self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
