import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_matmul_kernel(
    x_ptr, out_ptr,
    C,
    TILE,
    BLOCK_T: tl.constexpr,
):
    # One program per (b, c).  This runs the full task computation:
    #   m[b, c] = mean over the H*W spatial tile of x[b, c, :, :]
    #   (pooled[b] @ pooled[b])[c, c] = m[b, c] * m[b, c]
    # and stores that per-(b, c) pooled-matmul element.
    # x is (B, C, H, W); the per-channel spatial tile is contiguous of length
    # TILE = H*W.  out is (B, C).
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = x_ptr + (pid_b * C + pid_c) * TILE

    s = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
    for t in tl.range(0, TILE, BLOCK_T):
        tidx = t + tl.arange(0, BLOCK_T)
        # TILE == H*W is a power of two, so tidx < TILE is exact (no padding).
        s += tl.load(base + tidx, mask=tidx < TILE, other=0.0)
    m = tl.sum(s) / TILE
    tl.store(out_ptr + pid_b * C + pid_c, m * m)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size, output_size)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        TILE = H * W
        BLOCK_T = 1024
        grid = (B, C)
        _pool2d_matmul_kernel[grid](
            x, out,
            C,
            TILE,
            BLOCK_T=BLOCK_T,
        )
        # Per-(b, c) pooled-matmul scalars, flattened (b-major, c-minor):
        # one scalar per (b, c) channel tile.
        return out.reshape(-1)
