import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(x_ptr, out_ptr, row_stride, col_stride, N, BLOCK_SIZE: tl.constexpr):
    # Row-wise NaN-ignoring sum of a 2-D tensor (M, N) over dim 1.
    # NaN is dropped by the NaN-test (v == v) which is False only for NaN.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * row_stride
    x = tl.load(base + offs * col_stride, mask=mask, other=0.0)
    x = tl.where(x == x, x, 0.0)
    s = tl.sum(x, 0)
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        M = x.size(0)
        N = x.size(1)
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _nansum_row_kernel[(M,)](x, out, x.stride(0), x.stride(1), N, BLOCK_SIZE=BLOCK_SIZE)
        return out
