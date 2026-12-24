import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_kernel(x_ptr, y_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    # x_grid[i, j] = x[i]; y_grid[i, j] = y[j]
    # norm = sqrt(x[i]^2 + y[j]^2)
    xv2 = xv[:, None] * xv[:, None]
    yv2 = yv[None, :] * yv[None, :]
    res = tl.sqrt(xv2 + yv2)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_norm_kernel[grid](x, y, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
