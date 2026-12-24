import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(X, Mean, Amax,
                      M, N,
                      REDUCE_DIM: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # REDUCE_DIM == 1: each program handles BLOCK_M rows, reduce over N.
    # REDUCE_DIM == 0: each program handles BLOCK_N cols, reduce over M.
    if REDUCE_DIM == 1:
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask = mask_m[:, None]
        ptrs = X + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0)
        s = tl.sum(x, axis=1)
        mx = tl.max(x, axis=1)
        mean = s / N
        tl.store(Mean + offs_m, mean, mask=mask_m)
        tl.store(Amax + offs_m, mx, mask=mask_m)
    else:
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask = mask_n[None, :]
        ptrs = X + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0)
        s = tl.sum(x, axis=0)
        mx = tl.max(x, axis=0)
        mean = s / M
        tl.store(Mean + offs_n, mean, mask=mask_n)
        tl.store(Amax + offs_n, mx, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        dim = self.dimension
        if dim < 0:
            dim = x.dim() + dim
        M, N = x.shape[0], x.shape[1]
        if dim == 1:
            mean = torch.empty((M,), device=x.device, dtype=x.dtype)
            amax = torch.empty((M,), device=x.device, dtype=x.dtype)
            BM = 16
            BN = triton.next_power_of_2(N)
            _mean_amax_kernel[(triton.cdiv(M, BM),)](
                x, mean, amax, M, N, REDUCE_DIM=1, BLOCK_M=BM, BLOCK_N=BN)
        else:
            mean = torch.empty((N,), device=x.device, dtype=x.dtype)
            amax = torch.empty((N,), device=x.device, dtype=x.dtype)
            BN = 16
            BM = triton.next_power_of_2(M)
            _mean_amax_kernel[(triton.cdiv(N, BN),)](
                x, mean, amax, M, N, REDUCE_DIM=0, BLOCK_M=BM, BLOCK_N=BN)
        return mean, amax
