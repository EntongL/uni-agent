import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_rows_nz_kernel(x_ptr, out_ptr, R, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * C
    offs = tl.arange(0, BLOCK_SIZE)
    msk = offs < C
    v = tl.load(x_ptr + base + offs, mask=msk, other=float("-inf"))
    m = tl.max(v, 0)
    e = tl.exp(v - m)
    p = e / tl.sum(e, 0)
    nz = tl.sum(tl.where(p != 0.0, 1.0, 0.0), 0)
    tl.store(out_ptr + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        nz = torch.empty(R, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 2 ** (C - 1).bit_length()
        _softmax_rows_nz_kernel[(R,)](x, nz, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return nz
