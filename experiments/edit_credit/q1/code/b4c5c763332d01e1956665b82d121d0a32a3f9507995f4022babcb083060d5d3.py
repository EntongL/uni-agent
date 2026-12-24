import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr,
                         C, H, W,
                         BLOCK_C: tl.constexpr,
                         BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    # [BLOCK_C, BLOCK_HW] tile: x[n, c, hw]
    offs = c[:, None] * (H * W) + hw[None, :]
    tile = tl.load(x_ptr + pid * (C * H * W) + offs)
    tile = tl.math.tanh(tile)
    m = tl.max(tile, 1)  # [BLOCK_C]: max of class c over HW
    amax = tl.max(m, 0)  # scalar
    # argmax over c: smallest class index whose HW-max equals amax
    is_amax = (m == amax)
    cmax = tl.min(tl.where(is_amax, c, BLOCK_C), 0)
    is_max = (tile == amax) & (c[:, None] == cmax)
    out = tl.where(is_max, 1.0, 0.0)
    out_ptr += pid * C
    tl.store(out_ptr + c[:, None] * (H * W) + hw[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H, W), dtype=x.dtype, device=x.device)
        BC = triton.next_power_of_2(C)
        BHW = triton.next_power_of_2(H * W)
        _tanh_one_hot_kernel[(N,)](x, out, C, H, W,
                                   BLOCK_C=BC, BLOCK_HW=BHW)
        return out
