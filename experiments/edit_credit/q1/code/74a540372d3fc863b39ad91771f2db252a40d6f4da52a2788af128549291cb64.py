import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_relu_kernel(x_ptr, out_ptr, rows, cols, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col = pid
    row_offs = tl.arange(0, BLOCK)
    mask = row_offs < rows
    src = (row_offs - shift + rows) % rows
    x = tl.load(x_ptr + src * cols + col, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(out_ptr + row_offs * cols + col, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, in_features):
        super().__init__()
        self.shift_amount = shift_amount
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape[0], x.shape[1]
        shift = self.shift_amount % rows
        BLOCK = triton.next_power_of_2(rows)
        grid = (cols,)
        _roll_relu_kernel[grid](x, out, rows, cols, shift, BLOCK=BLOCK)
        return out
