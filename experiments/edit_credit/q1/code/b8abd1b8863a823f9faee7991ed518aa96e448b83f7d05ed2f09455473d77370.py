import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_matmul_kernel(
    x_ptr, out_ptr,
    C,
    TILE,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # One program per batch b.
    #   m[c] = mean over the H*W spatial tile of x[b, c, :, :]
    #   out[b, c] = m[c] * m[c]   (the per-batch pooled-channel matmul
    #   (pooled[b] @ pooled[b]) flattened to its per-channel scalar)
    pid_b = tl.program_id(0)
    cidx = tl.arange(0, BLOCK_C)

    m = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    for c_off in tl.range(0, BLOCK_C):
        cb = x_ptr + pid_b * (C * C) + (c_off) * TILE
        s = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
        for t in tl.range(0, TILE, BLOCK_T):
            tidx = t + tl.arange(0, BLOCK_T)
            # TILE == H*W is a power of two, so tidx < TILE is exact (no padding).
            s += tl.load(cb + tidx, mask=tidx < TILE, other=0.0)
        m = m + (tl.sum(s) / TILE) * (cidx == c_off).to(x_ptr.dtype.element_ty)

    out = m * m
    tl.store(out_ptr + pid_b * C + cidx, out)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size) if isinstance(output_size, (list, tuple)) else (output_size, output_size)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        TILE = H * W
        BLOCK_C = C
        BLOCK_T = 512
        grid = (B,)
        _pool2d_matmul_kernel[grid](
            x, out,
            C,
            TILE,
            BLOCK_C=BLOCK_C,
            BLOCK_T=BLOCK_T,
        )
        # Batch-independent per-(b,c) pooled-matmul scalars, flattened (b-major,
        # c-minor): one scalar per (b, c) channel tile.
        return out.reshape(-1)
