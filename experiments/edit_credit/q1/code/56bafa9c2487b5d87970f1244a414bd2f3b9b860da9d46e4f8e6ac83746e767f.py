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
    hw_idx = 0
    while hw_idx < hw_total:
        hw_end = min(hw_idx + BLOCK_HW, hw_total)
        cols = c_start + tl.arange(0, BLOCK_C)
        hw_off = hw_idx + tl.arange(0, BLOCK_HW)
        mask_hw = tl.arange(0, BLOCK_HW) < (hw_end - hw_idx)
        # x is [N, C, H, W], flatten HW: x[n, c, hw] = x_ptr[n * C * H * W + c * H * W + hw]
        base = n * C * H * W + cols[:, None] * H * W
        vals = tl.load(x_ptr + base + hw_off[None, :], mask=mask_hw[None, :], other=0)
        sums += tl.sum(vals, axis=1)
        hw_idx += BLOCK_HW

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
        BLOCK_HW = 4096
        grid = (N, C // BLOCK_C)
        _avgpool2d_matmul_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
