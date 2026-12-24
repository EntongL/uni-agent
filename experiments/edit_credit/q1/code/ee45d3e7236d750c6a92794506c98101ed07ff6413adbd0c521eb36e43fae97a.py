import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel_impl(x_ptr, out_ptr, batch, height, width, shift_h, shift_w,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    num_htiles = tl.cdiv(height, BLOCK_H)
    b = pid // num_htiles
    ht = pid % num_htiles

    src_b = (b - shift_h) % batch

    h_off = ht * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    h_mask = h_off < height

    src_h = (h_off - shift_w) % height

    src_idx = (src_b * height + src_h) * width + w_off
    vals = tl.load(x_ptr + src_idx, mask=h_mask[:, None], other=0.0)

    dst_idx = (b * height + h_off) * width + w_off
    tl.store(out_ptr + dst_idx, vals, mask=h_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        shift_h, shift_w = self.shift
        BLOCK_H = 8
        BLOCK_W = 256
        num_htiles = triton.cdiv(height, BLOCK_H)
        grid = (batch * num_htiles,)
        _roll_kernel_impl[grid](
            x, out, batch, height, width, shift_h, shift_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
