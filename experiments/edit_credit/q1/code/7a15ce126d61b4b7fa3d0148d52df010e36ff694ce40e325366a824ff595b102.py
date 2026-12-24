import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, batch, height, width,
                 shift_b, shift_h,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = height * width
    total = batch * hw
    offset = pid * BLOCK
    idx = offset + tl.arange(0, BLOCK)
    mask = idx < total

    # Compute output coordinates
    b = idx // hw
    hw_idx = idx % hw
    h = hw_idx // width
    w = hw_idx % width

    # torch.roll semantics: output[i] = input[(i - shift) % size]
    # Fix negative modulo: (a % n + n) % n
    b_src = ((b - shift_b) % batch + batch) % batch
    h_src = ((h - shift_h) % height + height) % height
    # width has no shift

    # Source flat index
    src_idx = (b_src * height + h_src) * width + w

    val = tl.load(x_ptr + src_idx, mask=mask, other=0)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        shift_b = self.shift[0]
        shift_h = self.shift[1]
        BLOCK = 4096
        total = batch * height * width
        grid = (triton.cdiv(total, BLOCK),)
        _roll_kernel[grid](
            x, out, batch, height, width,
            shift_b, shift_h,
            BLOCK=BLOCK,
        )
        return out
