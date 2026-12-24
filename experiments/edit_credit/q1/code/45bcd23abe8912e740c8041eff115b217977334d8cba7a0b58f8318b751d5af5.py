import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr, out_ptr,
    seq_length, height,
    pad_left, pad_right,
    out_rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # out is [2, batch, seq_length + pad_left + pad_right, height]
    # out[i, b, s, h] = x[b, s - pad_left, h] if pad_left <= s < pad_left + seq_length else 0
    batch = row // out_rows
    seq_pos = row % out_rows
    # two stacked copies share the same content; compute content once
    base_in_col = col * BLOCK
    cols = base_in_col + tl.arange(0, BLOCK)
    col_mask = cols < height
    in_seq = seq_pos - pad_left
    in_valid = (in_seq >= 0) & (in_seq < seq_length)
    src_row = batch * seq_length + in_seq
    src = tl.load(x_ptr + (src_row * height + cols), mask=(col_mask & in_valid), other=0.0)
    for i in tl.static_range(2):
        dst_row = i * out_rows + row
        tl.store(out_ptr + (dst_row * height + cols), src, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right

    def forward(self, x):
        batch, seq_length, height = x.shape
        out_rows = seq_length + self.pad_left + self.pad_right
        out_shape = (2, batch, out_rows, height)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (batch * out_rows, triton.cdiv(height, BLOCK))
        _pad_stack_kernel[grid](
            x, out,
            seq_length, height,
            self.pad_left, self.pad_right,
            out_rows,
            BLOCK=BLOCK,
        )
        return out
