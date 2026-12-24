import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, hw, BLOCK: tl.constexpr):
    # each program handles one (batch, channel) slice
    bc = tl.program_id(0)
    base = x_ptr + bc * hw
    # element-wise sum along the hw axis (sequential -> NaN propagates to total)
    total = tl.sum(tl.load(base + tl.arange(0, hw)))
    # nan_to_num default: nan -> 0, posinf -> max, neginf -> -min
    total = tl.where(total == total, total, 0)
    tl.store(out_ptr + bc, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch, channels, 1, 1), device=x.device, dtype=x.dtype)
        _sum_nan_to_num_kernel[(batch * channels,)](
            x, out, hw, BLOCK=hw,
        )
        return out
