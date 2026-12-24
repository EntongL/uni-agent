import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(x_ptr, out_ptr, H, W, C, BLOCK_ROWS: tl.constexpr, BLOCK_W: tl.constexpr):
    # each program handles one (batch, channel) pair
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base = (b * C + c) * H * W
    total = 0.0
    for i in range(0, H, BLOCK_ROWS):
        rows = i + tl.arange(0, BLOCK_ROWS)
        # load BLOCK_ROWS x BLOCK_W elements
        vals = tl.load(x_ptr + base + rows[:, None] * W + tl.arange(0, BLOCK_W)[None, :])
        total += tl.sum(vals)

    count = H * W
    mean_val = total / count
    result = mean_val * mean_val
    tl.store(out_ptr + b * C + c, result)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, 1, 1, device=x.device, dtype=x.dtype)
        grid = (B * C,)
        _avgpool_matmul_kernel[grid](x, out, H, W, C, BLOCK_ROWS=8, BLOCK_W=64)
        return out
