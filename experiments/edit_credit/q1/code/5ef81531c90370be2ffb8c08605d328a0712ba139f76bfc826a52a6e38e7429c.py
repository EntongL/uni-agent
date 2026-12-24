import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, M, N, num_elements, BLOCK_SIZE: tl.constexpr):
    # out[b, c, m, n] = x[b, c, m, n] * gx[n] * gy[m]
    # where gx[n] = -1 + 2*n/N, gy[m] = -1 + 2*m/M
    # (torch.meshgrid(linspace(-1,1,N), linspace(-1,1,M)))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_elements
    # flatten index -> (b, c, m, n) with n fastest
    n = offs % N
    m = (offs // N) % M
    gx = -1.0 + (2.0 * n.to(tl.float32)) / N
    gy = -1.0 + (2.0 * m.to(tl.float32)) / M
    xv = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, xv * gx * gy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        B, C, M, N = x.shape
        out = torch.empty_like(x)
        num_elements = B * C * M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(num_elements, BLOCK_SIZE),)
        _scale_kernel[grid](x, out, M, N, num_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
