import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU, applied to an NCHW activation tensor.
# PReLU with per-channel affine weight a_c: y = x if x > 0 else a_c * x.
# One program per channel (c = program_id(0)); the whole HW spatial plane of
# that channel is processed in a 2D [HW, BLOCK] tile so no mask is needed.

@triton.jit
def _tanh_prelu_channel(x_ptr, a_ptr, y_ptr,
                        M,
                        BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    offs_m = tl.arange(0, M)
    offs_b = tl.arange(0, BLOCK_SIZE)
    base = c * M
    x_2d = tl.load(x_ptr + base + offs_m[:, None] + offs_b[None, :])
    x_2d = tl.math.tanh(x_2d)
    a_c = tl.load(a_ptr + c)
    y_2d = tl.where(x_2d > 0.0, x_2d, a_c * x_2d)
    tl.store(y_ptr + base + offs_m[:, None] + offs_b[None, :], y_2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(self.num_parameters)

    def forward(self, x):
        dev = x.device
        if self.prelu.weight.device != dev:
            self.prelu.weight = self.prelu.weight.to(dev)
        a = self.prelu.weight.reshape(-1)
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        y = torch.empty_like(x)
        _tanh_prelu_channel[(C,)](
            x, a, y, HW,
            BLOCK_SIZE=triton.next_power_of_2(HW),
        )
        return y
