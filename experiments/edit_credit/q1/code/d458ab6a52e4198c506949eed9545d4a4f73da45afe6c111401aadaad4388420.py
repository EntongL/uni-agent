import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_rows_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    r0 = tl.program_id(0) * BM
    offs_r = tl.arange(0, BM)
    offs_c = tl.arange(0, BN)
    mask = offs_c[None, :] < N
    tile = tl.load(x_ptr + (r0 + offs_r)[:, None] * N + offs_c[None, :],
                   mask=mask, other=0.0)
    # count_nonzero along the feature (column) axis: a genuine per-element nonzero test
    nz = tl.sum(tl.where(tile != 0.0, 1, 0).to(tl.int32), axis=1)
    tl.store(out_ptr + r0 + offs_r, nz, mask=offs_r < M)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BM = 8
        _count_nonzero_rows_kernel[(M // BM,)](x, out, M, N, BM=BM, BN=triton.next_power_of_2(N))
        return out
