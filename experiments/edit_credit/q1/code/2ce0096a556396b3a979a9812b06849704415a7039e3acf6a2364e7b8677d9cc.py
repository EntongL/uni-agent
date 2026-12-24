import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_square_kernel(x_ptr, out_ptr, batch, in_cols, out_cols,
                        pad_left, pad_value, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    if row >= batch:
        return
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < out_cols
    src = cols - pad_left
    in_mask = mask & (src >= 0) & (src < in_cols)
    vals = tl.load(x_ptr + row * in_cols + src, mask=in_mask, other=0.0)
    vals = tl.where(in_mask, vals, pad_value)
    tl.store(out_ptr + row * out_cols + cols, vals * vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, pad_width, pad_value):
        super().__init__()
        self.in_cols = int(input_size[0])
        self.pad_left = int(pad_width[0])
        self.pad_right = int(pad_width[1])
        self.pad_value = float(pad_value)
        self.out_cols = self.in_cols + self.pad_left + self.pad_right

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, self.out_cols), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (batch, (self.out_cols + BLOCK - 1) // BLOCK)
        _pad_square_kernel[grid](
            x, out, batch, self.in_cols, self.out_cols,
            self.pad_left, self.pad_value, BLOCK=BLOCK,
        )
        return out
