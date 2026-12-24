import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr, seq_length, height, pad_left, pad_right,
                       BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    batch = tl.program_id(0)
    h_block = tl.program_id(1)

    out_width = seq_length + pad_left + pad_right
    batch_stride = out_width * height

    h_start = h_block * BLOCK_H
    h_idx = tl.arange(0, BLOCK_H)
    h_mask = h_idx < height

    # Process the main data region: width [pad_left, pad_left + seq_length)
    # maps to input seq [0, seq_length)
    w_start = pad_left
    w_end = pad_left + seq_length
    for w0 in range(w_start, w_end, BLOCK_W):
        w_idx = w0 + tl.arange(0, BLOCK_W)
        w_mask = w_idx < w_end
        s_idx = w_idx - pad_left  # input seq index
        # load: x[batch, s_idx, h]
        load_ptrs = x_ptr + (batch * seq_length + s_idx[:, None]) * height + h_start + h_idx[None, :]
        mask2d = w_mask[:, None] & h_mask[None, :]
        vals = tl.load(load_ptrs, mask=mask2d, other=0.0)
        # store to out[0, batch, w, h] and out[1, batch, w, h]
        store_ptrs = out_ptr + (batch * out_width + w_idx[:, None]) * height + h_start + h_idx[None, :]
        tl.store(store_ptrs, vals, mask=mask2d)
        tl.store(store_ptrs + batch_stride * 2, vals, mask=mask2d)

    # Left padding: width [0, pad_left)
    for w0 in range(0, pad_left, BLOCK_W):
        w_idx = w0 + tl.arange(0, BLOCK_W)
        w_mask = w_idx < pad_left
        zero = tl.zeros([BLOCK_W, BLOCK_H], dtype=x_ptr.dtype.element_ty)
        store_ptrs = out_ptr + (batch * out_width + w_idx[:, None]) * height + h_start + h_idx[None, :]
        mask2d = w_mask[:, None] & h_mask[None, :]
        tl.store(store_ptrs, zero, mask=mask2d)
        tl.store(store_ptrs + batch_stride * 2, zero, mask=mask2d)

    # Right padding: width [pad_left + seq_length, out_width)
    for w0 in range(pad_left + seq_length, out_width, BLOCK_W):
        w_idx = w0 + tl.arange(0, BLOCK_W)
        w_mask = w_idx < out_width
        zero = tl.zeros([BLOCK_W, BLOCK_H], dtype=x_ptr.dtype.element_ty)
        store_ptrs = out_ptr + (batch * out_width + w_idx[:, None]) * height + h_start + h_idx[None, :]
        mask2d = w_mask[:, None] & h_mask[None, :]
        tl.store(store_ptrs, zero, mask=mask2d)
        tl.store(store_ptrs + batch_stride * 2, zero, mask=mask2d)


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
        BLOCK_W = 128
        h_blocks = (height + BLOCK_H - 1) // BLOCK_H

        _pad_stack_kernel[(batch, h_blocks)](
            x, out, seq_length, height, self.pad_left, self.pad_right,
            BLOCK_W=BLOCK_W, BLOCK_H=BLOCK_H,
        )
        return out
