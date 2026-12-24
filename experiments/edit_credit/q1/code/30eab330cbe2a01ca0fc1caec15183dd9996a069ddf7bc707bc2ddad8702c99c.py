import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_copy(out_ptr, x_ptr, B, H, W, SB, SH, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # grid: (B,) ; each program handles one batch element's [H, W] plane
    b = tl.program_id(0)
    sb = (b - SB + B) % B
    for h_start in range(0, H, BLOCK_H):
        h_idx = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_idx < H
        sh = (h_idx - SH + H) % H
        src_row_base = (sb * H + sh) * W
        dst_row_base = (b * H + h_idx) * W
        for w_start in range(0, W, BLOCK_W):
            w_idx = w_start + tl.arange(0, BLOCK_W)
            src_2d = src_row_base[:, None] + w_idx[None, :]
            vals = tl.load(x_ptr + src_2d, mask=h_mask[:, None], other=0)
            dst_2d = dst_row_base[:, None] + w_idx[None, :]
            tl.store(out_ptr + dst_2d, vals, mask=h_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        BLOCK_H = 32
        BLOCK_W = 256
        grid = (B,)
        _roll_copy[grid](out, x, B, H, W, self.shift[0], self.shift[1], BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
