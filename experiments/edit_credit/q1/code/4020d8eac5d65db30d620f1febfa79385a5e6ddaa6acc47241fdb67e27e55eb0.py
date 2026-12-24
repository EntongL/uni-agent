import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, height, width, hw):
    # x shape: (batch, channels, height, width)
    # roll shifts=(1,2) dims=(2,3): out[b,c,h,w] = x[b,c,(h-1)%H,(w-2)%W]
    bc = tl.program_id(0)
    hw_id = tl.program_id(1)
    h = hw_id // width
    w = hw_id % width
    src_h = (h - 1) % height
    src_w = (w - 2) % width
    val = tl.load(x_ptr + (bc * hw + src_h * width + src_w))
    result = tl.math.tanh(val)
    tl.store(out_ptr + (bc * hw + h * width + w), result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        hw = height * width
        grid = (batch * channels, hw)
        _roll_tanh_kernel[grid](x, out, height, width, hw)
        return out
