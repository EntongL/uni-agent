import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool2d_matmul_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (n, c_block) tile
    n = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C

    # Compute average over H*W for each channel in this block
    hw_total = H * W
    # Loop over the spatial dimensions in tiles
    sums = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
    hw_idx = 0
    while hw_idx < hw_total:
        hw_end = min(hw_idx + BLOCK_HW, hw_total)
        # Load [BLOCK_C, BLOCK_HW] tile: x[n, c_start+c, h, w]
        # flatten HW: index = h * W + w
        cols = c_start + tl.arange(0, BLOCK_C)
        hw_off = hw_idx + tl.arange(0, BLOCK_HW)
        mask_hw = tl.arange(0, BLOCK_HW) < (hw_end - hw_idx)
        vals = tl.load(x_ptr + (n * C + cols)[None, :] * W * H + hw_off[None, :], mask=mask_hw[None, :], other=0)
        sums += tl.sum(vals, axis=1)
        hw_idx += BLOCK_HW

    avg = sums / hw_total
    # matmul: [1,1] @ [1,1] = avg[n,c] * avg[n,c] (element-wise square since 1x1)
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
        BLOCK_HW = 4096
        grid = (N, C // BLOCK_C)
        _avgpool2d_matmul_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
