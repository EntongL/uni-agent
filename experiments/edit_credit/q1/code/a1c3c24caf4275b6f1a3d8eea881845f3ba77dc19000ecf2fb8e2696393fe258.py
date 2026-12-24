import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, height, width, BLOCK: tl.constexpr):
    # x shape: (batch, channels, height, width)
    # roll shifts=(1,2) dims=(2,3): out[b,c,h,w] = x[b,c,(h-1)%H,(w-2)%W]
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    # load the source row: src_h = (h - 1) % height
    src_h = (h - 1) % height
    w = tl.program_id(3)
    src_w = (w - 2) % width
    val = tl.load(x_ptr + ((b * tl.cdiv(height, 1) + 0) * 0) + ((b * height + src_h) * width + src_w))
    # tanh
    result = tl.math.tanh(val)
    tl.store(out_ptr + ((b * height + h) * width + w), result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        grid = (batch, channels, height, width)
        _roll_tanh_kernel[grid](x, out, height, width, BLOCK=1)
        return out
