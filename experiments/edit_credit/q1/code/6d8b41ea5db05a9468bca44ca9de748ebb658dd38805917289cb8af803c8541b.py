import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(X, Y,
                    BW, PL, PR,
                    total_cols,
                    PAD_VAL,
                    BLOCK_SIZE: tl.constexpr):
    # X shape: (BL, BW)
    # Y shape: (BL, BW + PL + PR)  -- ConstantPad1d pads only the last dim
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_cols
    in_range = (offs >= PL) & (offs < PL + BW)
    x_val = tl.load(X + row * BW + (offs - PL), mask=in_range & mask, other=PAD_VAL)
    out = tl.cos(x_val)
    tl.store(Y + row * total_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding_size = padding_size
        self.padding_value = padding_value

    def forward(self, x):
        BL, BW = x.shape
        PL, PR = self.padding_size
        total_cols = BW + PL + PR
        y = torch.empty((BL, total_cols), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (BL, triton.cdiv(total_cols, BLOCK_SIZE))
        _pad_cos_kernel[grid](x, y, BW, PL, PR, total_cols,
                              self.padding_value, BLOCK_SIZE=BLOCK_SIZE)
        return y
