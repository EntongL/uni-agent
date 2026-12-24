import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_scale_kernel(x_ptr, out_ptr, B, C, M, N, BLOCK_SIZE: tl.constexpr):
    # out[b, c, m, n] = x[b, c, m, n] * gx[n] * gy[m]
    # where gx[n] = -1 + 2*n/N  (torch.meshgrid(linspace(-1,1,N), linspace(-1,1,M)))
    # and  gy[m] = -1 + 2*m/M.
    # Each program owns one (b, c, m) plane and vectorizes the n dimension.
    b = tl.program_id(0)
    c = tl.program_id(1)
    m = tl.program_id(2)

    offs_n = tl.arange(0, BLOCK_SIZE)
    mask = offs_n < N

    gy = -1.0 + (2.0 * m) / M
    gx = -1.0 + (2.0 * offs_n.to(tl.float32)) / N

    base = ((b * C + c) * M + m) * N
    xv = tl.load(x_ptr + base + offs_n, mask=mask)
    tl.store(out_ptr + base + offs_n, xv * gx * gy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        B, C, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        while BLOCK_SIZE < N:
            BLOCK_SIZE *= 2
        grid = (B, C, M)
        _meshgrid_scale_kernel[grid](x, out, B, C, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
