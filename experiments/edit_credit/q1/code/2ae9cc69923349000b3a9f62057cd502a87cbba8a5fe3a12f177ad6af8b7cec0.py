import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(x_ptr, out_ptr, hw, BLOCK: tl.constexpr):
    # each program handles one (batch, channel) slice
    bc = tl.program_id(0)
    base = x_ptr + bc * hw
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, hw, BLOCK):
        vals = tl.load(base + off + tl.arange(0, BLOCK))
        # replace nan with 0 before summing so a single nan doesn't poison the sum
        vals = tl.where(tl.isnan(vals), 0, vals)
        total += tl.sum(vals)
    # nan_to_num default: nan -> 0, posinf -> max, neginf -> -min
    total = tl.where(tl.isnan(total), 0, total)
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
            x, out, hw, BLOCK=1024,
        )
        return out
