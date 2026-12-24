import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool2d_matmul_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c_block) tile
    n = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C

    # Compute average over H*W for each channel in this block
    hw_total = H * W
    sums = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    for h in range(0, H, BLOCK_H):
        for w in range(0, W, BLOCK_W):
            cols = c_start + tl.arange(0, BLOCK_C)
            h_off = h + tl.arange(0, BLOCK_H)
            w_off = w + tl.arange(0, BLOCK_W)
            base = n * C * H * W + cols[:, None, None] * H * W + h_off[None, :, None] * W + w_off[None, None, :]
            vals = tl.load(x_ptr + base)
            sums += tl.sum(vals, axis=(1, 2))

    avg = sums / hw_total
    result = avg * avg
    out_cols = c_start + tl.arange(0, BLOCK_C)
    tl.store(out_ptr + (n * C + out_cols), result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_C = 16
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, C // BLOCK_C)
        _avgpool2d_matmul_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
