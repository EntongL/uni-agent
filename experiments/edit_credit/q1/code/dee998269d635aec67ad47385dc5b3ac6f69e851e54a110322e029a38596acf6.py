import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(
    x_ptr, out_ptr, batch, height, width, BLOCK: tl.constexpr
):
    # Each program handles one (batch, width) column
    # Softmax is along the height axis (dim=1)
    bw = tl.program_id(0)
    b = bw // width
    w = bw % width
    # Load the column: x[b, :, w] -> stride is width
    offs = tl.arange(0, BLOCK)
    mask = offs < height
    col = tl.load(x_ptr + (b * height + offs) * width + w, mask=mask, other=float('-inf'))
    col = col - tl.max(col, axis=0)
    exp = tl.exp(col)
    result = exp / tl.sum(exp, axis=0)
    result = tl.cos(result)
    tl.store(out_ptr + (b * height + offs) * width + w, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        BLOCK = triton.next_power_of_2(height)
        grid = (batch * width,)
        _softmax_cos_kernel[grid](x, out, batch, height, width, BLOCK=BLOCK)
        return out
