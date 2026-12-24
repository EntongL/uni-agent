import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(
    x_ptr, mean_ptr, amax_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask = mask_m[:, None]

    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(base, mask=mask, other=0.0)

    s = tl.sum(x, axis=1)
    mx = tl.max(x, axis=1)

    mean = s / N
    tl.store(mean_ptr + offs_m, mean, mask=mask_m)
    tl.store(amax_ptr + offs_m, mx, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        dim = self.dimension
        ndim = x.dim()
        if dim < 0:
            dim = ndim + dim

        # Move the reduction dim to the last axis, then flatten to 2D (M, R).
        x2 = x.movedim(dim, -1).contiguous()
        R = x2.shape[-1]
        flat = x2.reshape(-1, R)
        M = flat.shape[0]

        mean = torch.empty((M,), device=x.device, dtype=x.dtype)
        amax = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(R)
        grid = (triton.cdiv(M, BLOCK_M),)
        _mean_amax_kernel[grid](flat, mean, amax, M, R,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        out_shape = x.shape[:dim] + x.shape[dim + 1:]
        return mean.reshape(out_shape), amax.reshape(out_shape)
