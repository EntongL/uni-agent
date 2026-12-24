import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, batch, height, width, shift_h, shift_w,
                 BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // height
    h = pid % height
    src_b = (b - shift_h) % batch
    src_h = (h - shift_w) % height
    w_offsets = tl.arange(0, BLOCK_W)
    src_idx = (src_b * height + src_h) * width + w_offsets
    dst_idx = (b * height + h) * width + w_offsets
    vals = tl.load(x_ptr + src_idx)
    tl.store(out_ptr + dst_idx, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        shift_h, shift_w = self.shift
        BLOCK_W = 256
        grid = (batch * height,)
        _roll_kernel[grid](
            x, out, batch, height, width, shift_h, shift_w,
            BLOCK_W=BLOCK_W,
        )
        return out
