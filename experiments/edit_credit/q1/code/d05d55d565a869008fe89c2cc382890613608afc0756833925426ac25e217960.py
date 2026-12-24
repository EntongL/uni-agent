import torch
import triton
import triton.language as tl


@triton.jit
def _sum_roll_kernel(x_ptr, out_ptr, M, N, dim, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is [M, N]; sum along dim (0 or 1), then roll by 1 along dim 0 of result.
    pid = tl.program_id(0)
    if dim == 0:
        # sum over M for each column j -> result[j] of length N
        j = pid
        offs_m = tl.arange(0, BLOCK_M)
        total = tl.zeros([BLOCK_N], dtype=x_ptr.dtype.element_ty)
        for m0 in range(0, M, BLOCK_M):
            block = tl.load(x_ptr + (m0 + offs_m)[:, None] * N + j, mask=(m0 + offs_m)[:, None] < M, other=0)
            total += tl.sum(block, axis=0)
        # roll by 1 along dim 0: out[j] = result[(j-1) % N]
        src = (j - 1) % N
        val = tl.load(x_ptr + 0 * N + src)  # placeholder, replaced below
        # Actually result is computed per-column; we need result[(j-1)%N].
        # Recompute the source column sum.
        offs_m2 = tl.arange(0, BLOCK_M)
        src_total = tl.zeros([BLOCK_N], dtype=x_ptr.dtype.element_ty)
        for m0 in range(0, M, BLOCK_M):
            block = tl.load(x_ptr + (m0 + offs_m2)[:, None] * N + src, mask=(m0 + offs_m2)[:, None] < M, other=0)
            src_total += tl.sum(block, axis=0)
        tl.store(out_ptr + j, src_total)
    else:
        # sum over N for each row i -> result[i] of length M
        i = pid
        offs_n = tl.arange(0, BLOCK_N)
        total = tl.zeros([BLOCK_M], dtype=x_ptr.dtype.element_ty)
        for n0 in range(0, N, BLOCK_N):
            block = tl.load(x_ptr + i * N + (n0 + offs_n)[None, :], mask=(n0 + offs_n)[None, :] < N, other=0)
            total += tl.sum(block, axis=1)
        src = (i - 1) % M
        offs_n2 = tl.arange(0, BLOCK_N)
        src_total = tl.zeros([BLOCK_M], dtype=x_ptr.dtype.element_ty)
        for n0 in range(0, N, BLOCK_N):
            block = tl.load(x_ptr + src * N + (n0 + offs_n2)[None, :], mask=(n0 + offs_n2)[None, :] < N, other=0)
            src_total += tl.sum(block, axis=1)
        tl.store(out_ptr + i, src_total)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            out = torch.empty(N, dtype=x.dtype, device=x.device)
            grid = (N,)
            _sum_roll_kernel[grid](x, out, M, N, 0, BLOCK_M=64, BLOCK_N=1)
        else:
            out = torch.empty(M, dtype=x.dtype, device=x.device)
            grid = (M,)
            _sum_roll_kernel[grid](x, out, M, N, 1, BLOCK_M=1, BLOCK_N=64)
        return out
