import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, Out, seq_length, height, pad_left, pad_right,
                      PAD_VALUE, BLOCK_SEQ: tl.constexpr, BLOCK_H: tl.constexpr):
    # Output shape: (batch, 2, seq_length + pad_left + pad_right, height)
    # Out[b, 0, :, :] == Out[b, 1, :, :] == padded x
    total_seq = seq_length + pad_left + pad_right
    batch = tl.num_programs(0) // 1  # not used; grid over (seq_blocks, height_blocks)
    pid = tl.program_id(0)
    # grid: (total_seq // BLOCK_SEQ, height // BLOCK_H, batch)
    seq_block = tl.program_id(0)
    h_block = tl.program_id(1)
    b = tl.program_id(2)

    seq_off = seq_block * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    h_off = h_block * BLOCK_H + tl.arange(0, BLOCK_H)

    # source index in original x: seq position p maps to x[b, p - pad_left, h]
    src_seq = seq_off - pad_left
    valid = (src_seq >= 0) & (src_seq < seq_length) & (seq_off < total_seq) & (h_off < height)

    x_ptrs = X + ((b * seq_length + src_seq) * height + h_off)
    vals = tl.load(x_ptrs, mask=valid, other=PAD_VALUE)

    # write to both stacked copies
    out_base = (b * 2 * total_seq) * height
    out0 = Out + (out_base + seq_off * height + h_off)
    out1 = Out + (out_base + total_seq * height + seq_off * height + h_off)
    store_mask = (seq_off < total_seq) & (h_off < height)
    tl.store(out0, vals, mask=store_mask)
    tl.store(out1, vals, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        total_seq = seq_length + self.pad_left + self.pad_right
        out = torch.empty((batch, 2, total_seq, height), device=x.device, dtype=x.dtype)

        BLOCK_SEQ = 32
        BLOCK_H = 32
        grid = (
            (total_seq + BLOCK_SEQ - 1) // BLOCK_SEQ,
            (height + BLOCK_H - 1) // BLOCK_H,
            batch,
        )
        _pad_stack_kernel[grid](
            x, out, seq_length, height, self.pad_left, self.pad_right,
            self.pad_value, BLOCK_SEQ=BLOCK_SEQ, BLOCK_H=BLOCK_H,
        )
        return out
