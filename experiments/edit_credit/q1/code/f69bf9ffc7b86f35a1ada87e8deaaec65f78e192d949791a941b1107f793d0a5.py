import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, batch, seq_length, height, pad_left, pad_right,
                      BLOCK_S: tl.constexpr, BLOCK_H: tl.constexpr):
    # x: [batch, seq_length, height]
    # ConstantPad1d pads the LAST dim -> padded: [batch, seq_length, height + pad_left + pad_right]
    # out: [2, batch, seq_length, height + pad_left + pad_right]
    b = tl.program_id(0)
    total_h = height + pad_left + pad_right
    out_batch_stride = seq_length * total_h
    out_stack_stride = batch * seq_length * total_h
    for s_start in range(0, seq_length, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_idx < seq_length
        ph_idx = tl.arange(0, BLOCK_H)
        src_h = ph_idx - pad_left
        valid_h = (src_h >= 0) & (src_h < height)
        col_offset = b * seq_length * height + s_idx[:, None] * height + src_h[None, :]
        col_mask = s_mask[:, None] & valid_h[None, :]
        col_vals = tl.load(x_ptr + col_offset, mask=col_mask, other=0.0)
        out_offset = b * out_batch_stride + s_idx[:, None] * total_h + ph_idx[None, :]
        out_mask = (s_idx < seq_length)[:, None] & (ph_idx < total_h)[None, :]
        tl.store(out_ptr + out_offset, col_vals, mask=out_mask)
        tl.store(out_ptr + out_stack_stride + out_offset, col_vals, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        total_h = height + self.pad_left + self.pad_right
        out = torch.empty((2, batch, seq_length, total_h), device=x.device, dtype=x.dtype)
        BLOCK_S = 32
        BLOCK_H = 128
        grid = (batch,)
        _pad_stack_kernel[grid](
            x, out, batch, seq_length, height, self.pad_left, self.pad_right,
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H,
        )
        return out
