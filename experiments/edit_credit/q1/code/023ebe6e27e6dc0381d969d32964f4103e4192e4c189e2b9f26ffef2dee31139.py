import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, H, W, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    batch_idx = pid // C
    chan_idx = pid % C
    base = x_ptr + (batch_idx * C + chan_idx) * H * W
    total = 0.0
    for i in range(0, H, BLOCK_SIZE):
        for j in range(0, W, BLOCK_SIZE):
            offs_i = i + tl.arange(0, BLOCK_SIZE)
            offs_j = j + tl.arange(0, BLOCK_SIZE)
            block = tl.load(base + offs_i[:, None] * W + offs_j[None, :])
            total += tl.sum(block)
    mean_val = total / (H * W)
    out_ptr[pid] = mean_val * mean_val


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, 1, 1, device=x.device, dtype=x.dtype)
        grid = (B * C,)
        _pool_square_kernel[grid](x, out, H, W, C, BLOCK_SIZE=64)
        return out
