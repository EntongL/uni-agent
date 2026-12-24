import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, seq_length, height, pad_left, pad_right,
                       BLOCK_SEQ: tl.constexpr, BLOCK_H: tl.constexpr):
    # x: [batch, seq_length, height]
    # padded: [batch, seq_length + pad_left + pad_right, height]
    # out: [2, batch, seq_length + pad_left + pad_right, height]
    batch = tl.num_programs(0)
    b = tl.program_id(0)
    total_seq = seq_length + pad_left + pad_right
    # out stride for batch dim: total_seq * height
    out_batch_stride = total_seq * height
    # iterate over seq blocks
    for s_start in range(0, total_seq, BLOCK_SEQ):
        s_idx = s_start + tl.arange(0, BLOCK_SEQ)
        h_idx = tl.arange(0, BLOCK_H)
        # source seq index in x
        src_s = s_idx - pad_left
        mask_s = (s_idx < total_seq) & (src_s >= 0) & (src_s < seq_length)
        # load from x: [batch, seq, height] -> element (b, src_s, h)
        x_offset = b * seq_length * height + src_s[:, None] * height + h_idx[None, :]
        x_mask = mask_s[:, None] & (h_idx[None, :] < height)
        vals = tl.load(x_ptr + x_offset, mask=x_mask, other=0.0)
        # write to out[0, b, s_idx, h] and out[1, b, s_idx, h]
        out_offset = b * out_batch_stride + s_idx[:, None] * height + h_idx[None, :]
        out_mask = (s_idx < total_seq)[:, None] & (h_idx[None, :] < height)
        tl.store(out_ptr + out_offset, vals, mask=out_mask)
        tl.store(out_ptr + out_batch_stride + out_offset, vals, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        total_seq = seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch, total_seq, height), device=x.device, dtype=x.dtype)
        BLOCK_SEQ = 32
        BLOCK_H = 64
        grid = (batch,)
        _pad_stack_kernel[grid](
            x, out, seq_length, height, self.pad_left, self.pad_right,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_H=BLOCK_H,
        )
        return out
