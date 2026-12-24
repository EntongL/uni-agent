import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(x_ptr, mean_ptr, amax_ptr,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Reduce along the last (column) axis: one program per row.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    mean = tl.sum(x, axis=1) / N
    amax = tl.max(x, axis=1)
    tl.store(mean_ptr + offs_m, mean, mask=offs_m < M)
    tl.store(amax_ptr + offs_m, amax, mask=offs_m < M)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        dim = self.dimension
        if dim < 0:
            dim = x.dim() + dim
        if dim == 1:
            y = x.contiguous()
            M, N = y.shape
            mean = torch.empty(M, device=y.device, dtype=y.dtype)
            amax = torch.empty(M, device=y.device, dtype=y.dtype)
            BLOCK_M = 16
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
            _mean_amax_kernel[grid](y, mean, amax, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
            return mean, amax
        # dim == 0: reduce along rows. Transpose is a view (no kernel); the
        # single Triton kernel reduces along the last axis of the transposed view.
        y = x.t().contiguous()
        M, N = y.shape
        mean = torch.empty(M, device=y.device, dtype=y.dtype)
        amax = torch.empty(M, device=y.device, dtype=y.dtype)
        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _mean_amax_kernel[grid](y, mean, amax, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return mean, amax
