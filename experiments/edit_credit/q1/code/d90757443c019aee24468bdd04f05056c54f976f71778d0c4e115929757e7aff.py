import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    j = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    total = tl.zeros([BLOCK_M], dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        block = tl.load(x_ptr + (m0 + offs_m) * N + j, mask=(m0 + offs_m) < M, other=0)
        total += block.to(tl.float32)
    tl.store(out_ptr + j, tl.sum(total, axis=0))


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    i = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    total = tl.zeros([BLOCK_N], dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        block = tl.load(x_ptr + i * N + (n0 + offs_n), mask=(n0 + offs_n) < N, other=0)
        total += block.to(tl.float32)
    tl.store(out_ptr + i, tl.sum(total, axis=0))


@triton.jit
def _roll_kernel(src_ptr, out_ptr, L):
    i = tl.program_id(0)
    s = (i - 1) % L
    val = tl.load(src_ptr + s)
    tl.store(out_ptr + i, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        # torch.sum on a half/bfloat16 tensor returns float32; match that dtype.
        if x.dtype in (torch.float16, torch.bfloat16):
            out_dtype = torch.float32
        else:
            out_dtype = x.dtype
        if self.dim == 0:
            L = N
            sums = torch.empty(N, dtype=out_dtype, device=x.device)
            _sum_dim0_kernel[(N,)](x, sums, M, N, BLOCK_M=64)
        else:
            L = M
            sums = torch.empty(M, dtype=out_dtype, device=x.device)
            _sum_dim1_kernel[(M,)](x, sums, M, N, BLOCK_N=64)
        out = torch.empty(L, dtype=out_dtype, device=x.device)
        _roll_kernel[(L,)](sums, out, L)
        return out
