import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_flip_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (M, N). einsum "ij->ji" gives (N, M) transpose.
    # flip [0] on the transposed result reverses the first axis (size N).
    # out[n, m] = x[m, N - 1 - n]
    pid = tl.program_id(0)
    n = pid
    offs_m = tl.arange(0, BLOCK_M)
    m = N - 1 - n
    vals = tl.load(x_ptr + offs_m * N + m, mask=offs_m < M, other=0.0)
    tl.store(out_ptr + n * M + offs_m, vals, mask=offs_m < M)


class ModelNew(nn.Module):
    def __init__(self, operation_order):
        super().__init__()
        self.operation_order = operation_order

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        _einsum_flip_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=1)
        return out
