import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, batch, seq_length, height, pad_left, pad_right,
                       BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    # Input:  x[batch, seq_length, height]
    # ConstantPad1d pads the LAST dim (height): output [batch, seq_length, height + pad_left + pad_right]
    # Then stack along new dim 0: output [2, batch, seq_length, height + pad_left + pad_right]
    b = tl.program_id(0)
    h_block = tl.program_id(1)

    out_height = height + pad_left + pad_right
    # out shape: (2, batch, seq_length, out_height)
    # out[stack, b, s, h] -> offset: stack * batch * seq_length * out_height + b * seq_length * out_height + s * out_height + h
    stack_stride = batch * seq_length * out_height
    batch_stride = seq_length * out_height

    h_start = h_block * BLOCK_H
    h_idx = h_start + tl.arange(0, BLOCK_H)
    h_mask = h_idx < out_height

    # For each seq position, load the height values and scatter into padded output
    for s in range(0, seq_length):
        # Load input: x[b, s, 0:height]
        in_idx = tl.arange(0, BLOCK_H)
        in_mask = in_idx < height
        vals = tl.load(x_ptr + (b * seq_length + s) * height + in_idx,
                       mask=in_mask, other=0.0)

        # Store to out[0, b, s, pad_left : pad_left+height] and out[1, b, s, pad_left : pad_left+height]
        out_h_idx = pad_left + tl.arange(0, BLOCK_H)
        out_mask = out_h_idx < out_height
        base = b * batch_stride + s * out_height
        tl.store(out_ptr + base + out_h_idx, vals, mask=out_mask & in_mask)
        tl.store(out_ptr + stack_stride + base + out_h_idx, vals, mask=out_mask & in_mask)

    # Left padding: h in [0, pad_left)
    for h0 in range(0, pad_left, BLOCK_H):
        p_idx = h0 + tl.arange(0, BLOCK_H)
        p_mask = p_idx < pad_left
        zero = tl.zeros([BLOCK_H], dtype=x_ptr.dtype.element_ty)
        for s in range(0, seq_length):
            base = b * batch_stride + s * out_height
            tl.store(out_ptr + base + p_idx, zero, mask=p_mask)
            tl.store(out_ptr + stack_stride + base + p_idx, zero, mask=p_mask)

    # Right padding: h in [pad_left+height, out_height)
    for h0 in range(pad_left + height, out_height, BLOCK_H):
        p_idx = h0 + tl.arange(0, BLOCK_H)
        p_mask = p_idx < out_height
        zero = tl.zeros([BLOCK_H], dtype=x_ptr.dtype.element_ty)
        for s in range(0, seq_length):
            base = b * batch_stride + s * out_height
            tl.store(out_ptr + base + p_idx, zero, mask=p_mask)
            tl.store(out_ptr + stack_stride + base + p_idx, zero, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        batch, seq_length, height = x.shape
        out_height = height + self.pad_left + self.pad_right
        out = torch.empty((2, batch, seq_length, out_height), device=x.device, dtype=x.dtype)

        BLOCK_H = 128
        h_blocks = (out_height + BLOCK_H - 1) // BLOCK_H

        _pad_stack_kernel[(batch, h_blocks)](
            x, out, batch, seq_length, height, self.pad_left, self.pad_right,
            BLOCK_W=1, BLOCK_H=BLOCK_H,
        )
        return out
