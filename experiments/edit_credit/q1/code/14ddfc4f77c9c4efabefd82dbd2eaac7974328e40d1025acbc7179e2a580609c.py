import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, batch, height, width, BLOCK: tl.constexpr):
    # each program handles one (batch, height) row of width elements
    pid = tl.program_id(0)
    h = pid % height
    b = pid // height
    base = x_ptr + (b * height + h) * width
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for off in range(0, width, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < width
        total += tl.load(base + idx, mask=mask, other=0.0)
    s = tl.sum(total)
    result = tl.where(s > 0, s, 0.01 * s)
    # broadcast back to full width for this row
    for off in range(0, width, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < width
        tl.store(out_ptr + (b * height + h) * width + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, _, height, width = shape
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        grid = (batch * height,)
        _sum_leaky_relu_kernel[grid](x, out, batch, height, width, BLOCK=1024)
        return out
