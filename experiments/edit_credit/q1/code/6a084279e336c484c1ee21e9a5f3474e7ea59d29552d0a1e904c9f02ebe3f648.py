import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, M, N,
                              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # 2-D program index over the (M x N) spatial grid; each program writes a
    # BLOCK_H x BLOCK_W tile.  M == grid_shape[0] (rows), N == grid_shape[1] (cols).
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)   # row -> grid_y
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)   # col -> grid_x
    mask = (h[:, None] < M) & (w[None, :] < N)

    # Reproduce torch.linspace(-1, 1, n) == -1 + 2*i/(n-1) in fp32, then cast to
    # the input dtype exactly as the reference does (grid_x/grid_y are fp32 from
    # linspace, broadcast against the input in the elementwise product).
    gx = (-1.0 + 2.0 * (w.to(tl.float32) / (N - 1)))[None, :]
    gy = (-1.0 + 2.0 * (h.to(tl.float32) / (M - 1)))[:, None]

    offs = h[:, None] * M + w[None, :]
    x_val = tl.load(x_ptr + offs, mask=mask)

    # Match the reference's left-to-right order:  x * grid_x * grid_y == (x*gx)*gy
    val = (x_val * gx) * gy
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        M = self.grid_shape[0]
        N = self.grid_shape[1]
        out = torch.empty_like(x)
        x2 = x.reshape(-1, M * N)
        out2 = out.reshape(-1, M * N)

        BLOCK_H = 16
        BLOCK_W = 32
        grid = (triton.cdiv(M, BLOCK_H), triton.cdiv(N, BLOCK_W))
        _meshgrid_linspace_kernel[grid](x2, out2, M, N,
                                        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
