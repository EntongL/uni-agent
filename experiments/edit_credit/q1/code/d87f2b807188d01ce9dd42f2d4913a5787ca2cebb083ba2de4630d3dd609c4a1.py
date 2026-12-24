import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, height, width, BLOCK_SIZE: tl.constexpr):
    bw = tl.program_id(0)
    b = bw // width
    w = bw % width
    rows = tl.arange(0, BLOCK_SIZE)
    mask = rows < height
    # element at (b, row, w) is at b*height*width + row*width + w
    x = tl.load(x_ptr + (b * height + rows) * width + w, mask=mask, other=0.0)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    result = tl.exp(s)
    tl.store(out_ptr + (b * height + rows) * width + w, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        height, width = x.shape[1], x.shape[2]
        grid = (x.shape[0] * width,)
        _softmax_exp_kernel[grid](x, out, height, width, BLOCK_SIZE=32)
        return out
