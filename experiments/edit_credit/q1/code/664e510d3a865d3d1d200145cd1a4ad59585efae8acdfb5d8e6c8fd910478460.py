import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_rows_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    nz = tl.sum(tl.where(x != 0.0, 1, 0).to(tl.int32), axis=0)
    tl.store(out_ptr + row, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = F.softmax(x, dim=self.input_size)
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(max(1, N))
        _count_nonzero_rows_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
