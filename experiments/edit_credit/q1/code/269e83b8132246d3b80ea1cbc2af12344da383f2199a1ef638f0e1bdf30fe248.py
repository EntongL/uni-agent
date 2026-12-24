import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, weight_ptr, CHANNELS: tl.constexpr, HW: tl.constexpr):
    # Each program handles one batch element
    # x shape: (batch, CHANNELS, HW) where HW = height * width
    # PReLU: y = x if x > 0 else weight * x
    # Then normalize along dim=1 (channels): for each hw position, normalize across channels
    b = tl.program_id(0)
    # Load as 2D: (CHANNELS, HW)
    c_offs = tl.arange(0, CHANNELS)
    hw_offs = tl.arange(0, HW)
    # x_ptr is (batch, CHANNELS, HW), element (b, c, hw) is at b*CHANNELS*HW + c*HW + hw
    x = tl.load(x_ptr + b * CHANNELS * HW + c_offs[:, None] * HW + hw_offs[None, :])
    # PReLU
    w = tl.load(weight_ptr)
    y = tl.where(x > 0, x, w * x)
    # Normalize along channel dim (axis=0)
    ss = tl.sum(y * y, axis=0)  # shape (HW,)
    norm = tl.sqrt(ss)
    norm = tl.where(norm == 0, 1, norm)
    result = y / norm[None, :]
    tl.store(out_ptr + b * CHANNELS * HW + c_offs[:, None] * HW + hw_offs[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        _prelu_normalize_kernel[(batch,)](
            x, out, self.prelu.weight,
            CHANNELS=channels, HW=hw,
            num_warps=8,
        )
        return out
