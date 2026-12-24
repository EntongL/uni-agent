import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(x_ptr, out_ptr, H, W, C, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # each program handles one (batch, channel)
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c) * H * W
    total = 0.0
    for i in range(0, H, BLOCK_H):
        for j in range(0, W, BLOCK_W):
            rows = i + tl.arange(0, BLOCK_H)
            cols = j + tl.arange(0, BLOCK_W)
            mask = (rows < H)[:, None] & (cols < W)[None, :]
            vals = tl.load(x_ptr + base + rows[:, None] * W + cols[None, :], mask=mask, other=0.0)
            total += tl.sum(vals)

    count = H * W
    mean_val = total / count
    result = mean_val * mean_val
    out_ptr[b * C + c] = result


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, 1, 1, device=x.device, dtype=x.dtype)
        grid = (B, C)
        _avgpool_matmul_kernel[grid](x, out, H, W, C, BLOCK_H=16, BLOCK_W=16)
        return out
