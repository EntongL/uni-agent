import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(x_ptr, out_ptr, batch, height, width, shift0, shift1, BLOCK_SIZE: tl.constexpr):
    hw = height * width
    total = batch * height * width
    chunk = total // tl.num_programs(0)
    start = tl.program_id(0) * chunk

    for i in range(start, start + chunk, BLOCK_SIZE):
        idx = i + tl.arange(0, BLOCK_SIZE)
        b = idx // hw
        rem = idx % hw
        h = rem // width
        w = rem % width

        src_b = (b - shift0) % batch
        src_h = (h - shift1) % height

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
