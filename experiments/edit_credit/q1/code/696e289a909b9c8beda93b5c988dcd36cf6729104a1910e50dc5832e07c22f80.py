import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(x_ptr, mean_ptr, amax_ptr,
                      M, N,
                      REDUCE_N: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if REDUCE_N:
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        mean = tl.sum(x, axis=1) / N
        amax = tl.max(x, axis=1)
        tl.store(mean_ptr + offs_m, mean, mask=offs_m < M)
        tl.store(amax_ptr + offs_m, amax, mask=offs_m < M)
    else:
        pid = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        mean = tl.sum(x, axis=0) / M
        amax = tl.max(x, axis=0)
        tl.store(mean_ptr + offs_n, mean, mask=offs_n < N)
        tl.store(amax_ptr + offs_n, amax, mask=offs_n < N)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        dim = self.dimension
        if dim < 0:
            dim = x.dim() + dim
        M, N = x.shape
        if dim == 1:
            mean = torch.empty(M, device=x.device, dtype=x.dtype)
            amax = torch.empty(M, device=x.device, dtype=x.dtype)
            BLOCK_M = 16
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
            _mean_amax_kernel[grid](x, mean, amax, M, N,
                                    REDUCE_N=True,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            mean = torch.empty(N, device=x.device, dtype=x.dtype)
            amax = torch.empty(N, device=x.device, dtype=x.dtype)
            BLOCK_N = 16
            BLOCK_M = triton.next_power_of_2(M)
            grid = (triton.cdiv(N, BLOCK_N),)
            _mean_amax_kernel[grid](x, mean, amax, M, N,
                                    REDUCE_N=False,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return mean, amax
