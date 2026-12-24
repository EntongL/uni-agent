import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, OUT,
                                  R, C,
                                  softmax_dim, cnt_dim,
                                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * C

    if softmax_dim == 0:
        # softmax across columns (R values per col), then count along rows -> cnt = R
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < R
        x = tl.load(base + offs * C, mask=mask, other=float('-inf'))
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        s = tl.sum(e, 0)
        sm = e / s
        nz = tl.sum((sm != 0).to(tl.int32), 0)
        tl.store(OUT + row, nz)
    else:
        # softmax across rows (C values per row), then count along cols -> cnt = C
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        x = tl.load(base + offs, mask=mask, other=float('-inf'))
        m = tl.max(x, 0)
        e = tl.exp(x - m)
        s = tl.sum(e, 0)
        sm = e / s
        nz = tl.sum((sm != 0).to(tl.int32), 0)
        tl.store(OUT + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        smax = max(R, C)
        BLOCK_SIZE = triton.next_power_of_2(smax)
        OUT = torch.empty(R, dtype=x.dtype, device=x.device)
        _softmax_count_nonzero_kernel[(R,)](
            x, OUT, R, C, self.input_size, self.output_size,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return OUT
