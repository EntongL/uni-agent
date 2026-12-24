import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_scale_kernel(x_ptr, gx_ptr, gy_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # out[b, c, m, n] = x[b, c, m, n] * gx[n] * gy[m]
    # gx/gy are the precomputed torch.meshgrid(linspace(-1,1,N), linspace(-1,1,M))
    # factors (read-only tensors), so the factor values match the reference bit-for-bit.
    b = tl.program_id(0)
    c = tl.program_id(1)
    m = tl.program_id(2)

    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N

    gy = tl.load(gy_ptr + m)
    gx = tl.load(gx_ptr + offs_n, mask=mask)

    base = ((b * tl.num_programs(1) + c) * M + m) * N
    xv = tl.load(x_ptr + base + offs_n, mask=mask)
    tl.store(out_ptr + base + offs_n, xv * gx * gy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        M, N = self.grid_shape
        B, C = x.shape[0], x.shape[1]
        out = torch.empty_like(x)

        # Precompute the exact linspace/meshgrid factors on-device (reference semantics).
        gy = torch.linspace(-1, 1, M, device=x.device)  # grid_y[m]
        gx = torch.linspace(-1, 1, N, device=x.device)  # grid_x[n]

        BLOCK_SIZE = 128
        while BLOCK_SIZE < N:
            BLOCK_SIZE *= 2
        grid = (B, C, M)
        _meshgrid_scale_kernel[grid](x, gx, gy, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
