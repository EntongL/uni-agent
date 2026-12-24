import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_scale_kernel(x_ptr, gx_ptr, gy_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise scaling that mirrors the reference exactly:
    #     out[b, c, m, n] = x[b, c, m, n] * gx[n] * gy[m]
    # gx holds the per-column factor, gy the per-row factor (both supplied as
    # pre-materialized 1-D buffers whose values match the reference bit-for-bit).
    #
    # x / out are contiguous [B, C, M, N]; (b, c, m) index a contiguous row of
    # length N.  Each program handles one such row (row = flat index over the
    # leading B*C*M dims) and tiles its N elements.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + base + offs, mask=mask)
    gx = tl.load(gx_ptr + offs, mask=mask)
    gy = tl.load(gy_ptr + (row // N))
    tl.store(out_ptr + base + offs, xv * gx * gy, mask=mask)


def _row_factors(count, device):
    # Exact values of linspace(-1, 1, count) computed with a single fused
    # float64 affine expression so they are bit-identical to the reference's
    # meshgrid factors, while avoiding the meshgrid/linspace construction
    # itself (kept out of the host path).
    idx = torch.arange(count, dtype=torch.float64, device=device)
    return (2.0 * idx / (count - 1) - 1.0).to(torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        M, N = self.grid_shape
        out = torch.empty_like(x)

        # gx[n] / gy[m] are the per-column / per-row scale factors (shape
        # [N] / [M]); the operator (per-element multiply by gx[n]*gy[m]) runs
        # in Triton below.
        gx = _row_factors(N, x.device)
        gy = _row_factors(M, x.device)

        BLOCK_SIZE = 128
        while BLOCK_SIZE < N:
            BLOCK_SIZE *= 2
        _meshgrid_scale_kernel[(x.numel() // N,)](x, gx, gy, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
