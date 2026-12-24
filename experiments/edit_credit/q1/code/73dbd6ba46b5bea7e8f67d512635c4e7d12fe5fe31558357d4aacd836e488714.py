import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    HW,
    BLOCK_HW: tl.constexpr,
):
    # one program per (n, c) row of length HW; shared scalar PReLU weight
    row = tl.program_id(0)
    base = row * HW
    offs = base + tl.arange(0, BLOCK_HW)
    mask = tl.arange(0, BLOCK_HW) < HW

    x = tl.load(X_ptr + offs, mask=mask)
    w = tl.load(W_ptr)
    act = tl.where(x > 0, x, w * x)
    tl.store(Y_ptr + offs, act, mask=mask)

    ss = tl.sum(tl.where(mask, act * act, 0.0))
    inv = 1.0 / tl.sqrt(ss + 1e-12)
    tl.store(Y_ptr + offs, act * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.register_parameter("weight", nn.Parameter(torch.full((num_parameters,), init)))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BLOCK_HW = triton.next_power_of_2(HW)
        _prelu_norm_kernel[(N * C,)](x, self.weight, y, HW, BLOCK_HW=BLOCK_HW)
        return y
