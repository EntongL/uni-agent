import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(OUT + row * N + offs, e / s)


@triton.jit
def _count_nonzero_rows_kernel(S, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(S + row * N + offs)
    nz = tl.sum(tl.where(x != 0.0, 1, 0).to(tl.int32), 0)
    tl.store(OUT + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        N = shape[-1]
        R = int(torch.numel(x)) // N

        sm = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _softmax_row_kernel[(R,)](x, sm, N, BLOCK_SIZE=BLOCK)

        nz = torch.empty((R,), device=x.device, dtype=torch.int32)
        _count_nonzero_rows_kernel[(R,)](sm, nz, N, BLOCK_SIZE=BLOCK)

        if ndim == 1:
            return nz[0:1]
        return nz.reshape(shape[:-1])
