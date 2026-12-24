import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(x_ptr, out_ptr, H, W, C, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # each program handles one batch element and BLOCK_C channels
    b = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C
    base = b * C * H * W

    for c_idx in range(c_start, c_start + BLOCK_C):
        # sum over H*W elements for this channel
        total = 0.0
        for hw in range(0, H * W, BLOCK_HW):
            vals = tl.load(x_ptr + base + (c_idx) * H * W + hw + tl.arange(0, BLOCK_HW))
            total += tl.sum(vals)
        mean_val = total / (H * W)
        result = mean_val * mean_val
        tl.store(out_ptr + b * C + c_idx, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, 1, 1, device=x.device, dtype=x.dtype)
        BLOCK_C = 32
        grid = (B, C // BLOCK_C)
        _avgpool_matmul_kernel[grid](x, out, H, W, C, BLOCK_C=BLOCK_C, BLOCK_HW=4096)
        return out
