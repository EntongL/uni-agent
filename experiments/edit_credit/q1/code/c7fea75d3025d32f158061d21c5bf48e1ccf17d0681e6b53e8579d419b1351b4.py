import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(x_ptr, out_ptr, batch, height, width, shift0, shift1, BLOCK_SIZE: tl.constexpr):
    hw = height * width
    total = batch * height * width
    chunk = total // 256
    start = tl.program_id(0) * chunk

    for i in range(start, start + chunk, BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        b = idx // hw
        rem = idx % hw
        h = rem // width
        w = rem % width

        src_b = (b - shift0) % batch
        src_b = tl.where(src_b < 0, src_b + batch, src_b)
        src_h = (h - shift1) % height
        src_h = tl.where(src_h < 0, src_h + height, src_h)

        val = tl.load(x_ptr + src_b * hw + src_h * width + w)
        tl.store(out_ptr + idx, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift0 = shift[0]
        self.shift1 = shift[1]

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        grid = (256,)
        _roll3d_kernel[grid](x, out, batch, height, width, self.shift0, self.shift1, BLOCK_SIZE=2048)
        return out
