import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sub_clamp_acos_kernel(
    x_ptr,
    subv_ptr,
    out_ptr,
    acos_min,
    acos_max,
    HW,      # H*W
    C,       # in_channels
    total,   # total elements N*C*H*W
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # channel index for flat element offs: c = (offs // HW) % C
    c = (offs // HW) % C

    x = tl.load(x_ptr + offs, mask=mask)
    sv = tl.load(subv_ptr + c, mask=mask)

    y = x - sv
    y = tl.maximum(y, acos_min)
    y = tl.minimum(y, acos_max)
    y = libdevice.acos(y)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max
        self._C = sub_value_shape[0]

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        total = N * C * HW
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(total, BLOCK_SIZE)
        _sub_clamp_acos_kernel[(n_blocks,)](
            x,
            self.sub_value,
            out,
            self.acos_min,
            self.acos_max,
            HW,
            C,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
