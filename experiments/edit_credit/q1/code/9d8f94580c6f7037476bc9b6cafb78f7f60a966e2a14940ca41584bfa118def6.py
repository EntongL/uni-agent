import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr,
    out_ptr,
    M,            # grid rows  (grid_shape[0])
    K,            # grid cols  (grid_shape[1])
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    plane = tl.program_id(1)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)

    base = x_ptr + (plane * M + offs_m[:, None]) * K + offs_k[None, :]
    obase = out_ptr + (plane * M + offs_m[:, None]) * K + offs_k[None, :]

    xv = tl.load(base)

    # linspace(-1, 1, K) sampled at col index k  -> grid_x
    gx = -1.0 + 2.0 * (offs_k[None, :] / (K - 1))
    # linspace(-1, 1, M) sampled at row index m  -> grid_y
    gy = -1.0 + 2.0 * (offs_m[:, None] / (M - 1))

    out = xv * gx * gy
    tl.store(obase, out)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        out = torch.empty_like(x)
        M, K = self.grid_shape
        # Number of independent (M x K) planes = total elements / grid area.
        # This is independent of how many leading dims the input carries
        # (batch/channel), so the same kernel body is correct for either.
        planes = x.numel() // (M * K)
        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), planes)
        _meshgrid_linspace_kernel[grid](
            x,
            out,
            M,
            K,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
