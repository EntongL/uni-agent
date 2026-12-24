import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, gx_ptr, gy_ptr,
                              HW, M, N,
                              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # 1-D program index; tile the 2-D (M x N) spatial grid in a fixed layout.
    pid = tl.program_id(0)
    tiles_w = N // BLOCK_W          # N is a multiple of BLOCK_W
    pid_h = pid // tiles_w
    pid_w = pid % tiles_w

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < M) & (w[None, :] < N)

    # Load the exact linspace values the reference used (bit-identical by
    # construction) and broadcast gx[w] * gy[h] over the tile.
    gx = tl.load(gx_ptr + w, mask=(w < N), other=0.0)
    gy = tl.load(gy_ptr + h, mask=(h < M), other=0.0)
    g = gx[None, :] * gy[:, None]

    offs = h[:, None] * M + w[None, :]
    x_val = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x_val * g, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        M = self.grid_shape[0]
        N = self.grid_shape[1]
        HW = M * N
        out = torch.empty_like(x)
        x2 = x.reshape(-1, HW)
        out2 = out.reshape(-1, HW)

        # Reproduce torch.meshgrid(torch.linspace(-1,1,N), torch.linspace(-1,1,M))
        # exactly as the reference does (same linspace -> same bit values).
        gx = torch.linspace(-1, 1, N).to(x.device)
        gy = torch.linspace(-1, 1, M).to(x.device)

        BLOCK_W = 32
        tiles_w = N // BLOCK_W
        BLOCK_H = (M + tiles_w - 1) // tiles_w
        grid = (M * N // (BLOCK_H * BLOCK_W),)
        _meshgrid_linspace_kernel[grid](x2, out2, gx, gy, HW, M, N,
                                        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
