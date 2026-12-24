import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cat_kernel(x, out, ROWS, COLS, BLOCK_COLS: tl.constexpr):
    row = tl.num_programs(0) * 1 + tl.program_id(0)
    base = x + row * COLS
    # load row
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < COLS
    vals = tl.load(base + offs, mask=mask)
    m = tl.max(vals, 0)
    exps = tl.exp(vals - m)
    s = tl.sum(exps, 0)
    softmax_vals = exps / s
    # write to out[row, 0:COLS] and out[row, COLS:2*COLS]
    out_base = out + row * (2 * COLS)
    tl.store(out_base + offs, softmax_vals, mask=mask)
    tl.store(out_base + COLS + offs, softmax_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    def forward(self, x):
        ROWS, COLS = x.shape
        out = torch.empty((ROWS, 2 * COLS), device=x.device, dtype=x.dtype)
        BLOCK_COLS = triton.next_power_of_2(COLS)
        _softmax_cat_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_COLS=BLOCK_COLS)
        return out
