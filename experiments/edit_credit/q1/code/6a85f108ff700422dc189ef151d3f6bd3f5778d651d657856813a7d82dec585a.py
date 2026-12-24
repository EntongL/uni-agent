import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(x_ptr, y_ptr, out_ptr,
                        N, M,
                        BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # Each program handles a (BLOCK_N x BLOCK_M) tile of the output grid.
    # out[n, m] = x[n] >= y[m]
    rn = tl.arange(0, BLOCK_N)[:, None]
    rm = tl.arange(0, BLOCK_M)[None, :]
    mask = (rn < N) & (rm < M)
    xn = tl.load(x_ptr + rn, mask=(rn[:, 0] < N))          # (BLOCK_N,1) broadcast col
    xm_flat = tl.load(x_ptr + tl.arange(0, BLOCK_N), mask=(tl.arange(0, BLOCK_N) < N))
    ym_flat = tl.load(y_ptr + tl.arange(0, BLOCK_M), mask=(tl.arange(0, BLOCK_M) < M))
    xcol = tl.reshape(tl.broadcast_to(xm_flat[:, None], (BLOCK_N, 1)), (BLOCK_N, 1))
    yrow = tl.reshape(tl.broadcast_to(ym_flat[None, :], (1, BLOCK_M)), (1, BLOCK_M))
    val = xcol >= yrow
    tl.store(out_ptr + rn * M + rm, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, meshgrid_dim):
        super().__init__()
        self.input_dim = input_dim
        self.meshgrid_dim = meshgrid_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()   # rows from meshgrid(x, y): shape (len(x), len(y))
        M = y.numel()
        out = torch.empty((N, M), device=x.device, dtype=torch.bool)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        _meshgrid_ge_kernel[(1,)](x, y, out, N, M,
                                  BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
