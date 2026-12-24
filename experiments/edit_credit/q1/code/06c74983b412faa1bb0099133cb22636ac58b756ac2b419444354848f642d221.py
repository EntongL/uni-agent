import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool2d_matmul_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (n, c_block) tile
    n = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C

    # Compute average over H*W for each channel in this block
    hw_total = H * W
    sums = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    for hw_idx in range(0, hw_total, BLOCK_HW):
        cols = c_start + tl.arange(0, BLOCK_C)
        hw_off = hw_idx + tl.arange(0, BLOCK_HW)
        base = n * C * H * W + cols[:, None] * H * W + hw_off[None, :]
        vals = tl.load(x_ptr + base)
        sums += tl.sum(vals, axis=1)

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
        BLOCK_C = 32
        BLOCK_HW = 1024
        grid = (N, C // BLOCK_C)
        _avgpool2d_matmul_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
