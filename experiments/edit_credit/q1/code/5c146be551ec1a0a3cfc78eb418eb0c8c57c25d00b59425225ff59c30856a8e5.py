import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr,
    out_ptr,
    N,            # number of channels (dim 1)
    M,            # grid rows  (grid_shape[0])
    K,            # grid cols  (grid_shape[1])
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    base = x_ptr + (c * M + offs_m[:, None]) * K + offs_k[None, :]
    obase = out_ptr + (c * M + offs_m[:, None]) * K + offs_k[None, :]

    xv = tl.load(base)

    # linspace(-1, 1, K) sampled at col index k
    gx = -1.0 + 2.0 * (offs_k[None, :] / (K - 1))
    # linspace(-1, 1, M) sampled at row index m
    gy = -1.0 + 2.0 * (offs_m[:, None] / (M - 1))

    out = xv * gx * gy
    tl.store(obase, out)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        out = torch.empty_like(x)
        B, N, M, K = x.shape
        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), N)
        _meshgrid_linspace_kernel[grid](
            x,
            out,
            N,
            M,
            K,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
