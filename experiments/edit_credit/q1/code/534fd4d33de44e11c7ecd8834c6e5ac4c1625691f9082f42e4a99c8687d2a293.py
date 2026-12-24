import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, seq_length, height, pad_left, pad_right,
                       BLOCK_SEQ: tl.constexpr, BLOCK_H: tl.constexpr):
    batch = tl.program_id(0)
    seq_block = tl.program_id(1)
    h_block = tl.program_id(2)

    out_width = seq_length + pad_left + pad_right
    # output shape: (2, batch, out_width, height)
    # out index: [stack, batch, width, height]
    # stack dim is outermost: stride for stack = batch * out_width * height
    batch_stride = out_width * height
    width_stride = height

    seq_start = seq_block * BLOCK_SEQ
    seq_end = tl.minimum(seq_start + BLOCK_SEQ, seq_length)

    h_start = h_block * BLOCK_H
    h_end = tl.minimum(h_start + BLOCK_H, height)

    # For each width position in the padded output, map back to input seq index
    # width w corresponds to input seq index (w - pad_left)
    # valid when 0 <= (w - pad_left) < seq_length

    # Process the padded width range for this seq block
    # width range: [seq_start, seq_end) in input seq coords
    # padded width = seq_index + pad_left
    for s in range(seq_start, seq_end, 1):
        w = s + pad_left  # padded width index
        h_idx = tl.arange(0, BLOCK_H)
        h_mask = h_idx < (h_end - h_start)
        vals = tl.load(x_ptr + (batch * seq_length + s) * height + h_start + h_idx,
                       mask=h_mask, other=0.0)
        # store to both stack[0] and stack[1]
        base0 = (batch * out_width + w) * height + h_start + h_idx
        tl.store(out_ptr + base0, vals, mask=h_mask)
        tl.store(out_ptr + batch_stride * 2 + base0, vals, mask=h_mask)

    # Handle left padding: width 0 .. pad_left-1
    for w in range(0, pad_left, 1):
        h_idx = tl.arange(0, BLOCK_H)
        h_mask = h_idx < height
        zero = tl.zeros([BLOCK_H], dtype=x_ptr.dtype.element_ty)
        base0 = (batch * out_width + w) * height + h_idx
        tl.store(out_ptr + base0, zero, mask=h_mask)
        tl.store(out_ptr + batch_stride * 2 + base0, zero, mask=h_mask)

    # Handle right padding: width seq_length+pad_left .. out_width-1
    for w in range(seq_length + pad_left, out_width, 1):
        h_idx = tl.arange(0, BLOCK_H)
        h_mask = h_idx < height
        zero = tl.zeros([BLOCK_H], dtype=x_ptr.dtype.element_ty)
        base0 = (batch * out_width + w) * height + h_idx
        tl.store(out_ptr + base0, zero, mask=h_mask)
        tl.store(out_ptr + batch_stride * 2 + base0, zero, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        out_width = seq_length + self.pad_left + self.pad_right
        out = torch.empty((2, batch, out_width, height), device=x.device, dtype=x.dtype)

        BLOCK_H = 128
        h_blocks = (height + BLOCK_H - 1) // BLOCK_H

        grid = (batch, 1, h_blocks)
        _pad_stack_kernel[(grid,)](
            x, out, seq_length, height, self.pad_left, self.pad_right,
            BLOCK_SEQ=1, BLOCK_H=BLOCK_H,
        )
        return out
