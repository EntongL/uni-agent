import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, Out, NROW, B1, B2, BLOCK_SIZE: tl.constexpr):
    r = tl.arange(0, BLOCK_SIZE)
    row_in_out = r
    src_row = (NROW - 1) - r
    i = tl.arange(0, B1)
    j = tl.arange(0, B2)
    src_off = src_row[:, None, None] * (B1 * B2) + i[None, :, None] * B2 + j[None, None, :]
    out_off = row_in_out[:, None, None] * (B1 * B2) + i[None, :, None] * B2 + j[None, None, :]
    val = tl.load(X + src_off)
    sig = tl.sigmoid(val)
    tl.store(Out + out_off, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        s = x.shape
        _flip_sigmoid_kernel[(16,)](x, out, s[0], s[1], s[2], BLOCK_SIZE=s[0])
        return out
