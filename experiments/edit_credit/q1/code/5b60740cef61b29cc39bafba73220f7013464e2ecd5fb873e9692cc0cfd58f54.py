import torch
import triton
import triton.language as tl


@triton.jit
def _sum_roll_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # out[j] = sum over m of x[m, (j-1) % N], accumulated in float32
    j = tl.program_id(0)
    src = (j - 1) % N
    offs_m = tl.arange(0, BLOCK_M)
    total = tl.zeros([BLOCK_M], dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        block = tl.load(x_ptr + (m0 + offs_m) * N + src, mask=(m0 + offs_m) < M, other=0)
        total += block.to(tl.float32)
    tl.store(out_ptr + j, tl.sum(total, axis=0))


@triton.jit
def _sum_roll_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # out[i] = sum over n of x[(i-1) % M, n], accumulated in float32
    i = tl.program_id(0)
    src = (i - 1) % M
    offs_n = tl.arange(0, BLOCK_N)
    total = tl.zeros([BLOCK_N], dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        block = tl.load(x_ptr + src * N + (n0 + offs_n), mask=(n0 + offs_n) < N, other=0)
        total += block.to(tl.float32)
    tl.store(out_ptr + i, tl.sum(total, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        # torch.sum on half/bfloat16 returns float32; match that output dtype.
        if x.dtype in (torch.float16, torch.bfloat16):
            out_dtype = torch.float32
        else:
            out_dtype = x.dtype
        if self.dim == 0:
            out = torch.empty(N, dtype=out_dtype, device=x.device)
            _sum_roll_dim0_kernel[(N,)](x, out, M, N, BLOCK_M=64)
        else:
            out = torch.empty(M, dtype=out_dtype, device=x.device)
            _sum_roll_dim1_kernel[(M,)](x, out, M, N, BLOCK_N=64)
        return out
