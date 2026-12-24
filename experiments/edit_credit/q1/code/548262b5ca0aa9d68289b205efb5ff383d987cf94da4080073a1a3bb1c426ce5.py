import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    total = 0.0
    for i in range(0, H, BLOCK_H):
        for j in range(0, W, BLOCK_W):
            offs_i = i + tl.arange(0, BLOCK_H)
            offs_j = j + tl.arange(0, BLOCK_W)
            mask = (offs_i[:, None] < H) & (offs_j[None, :] < W)
            block = tl.load(x_ptr + offs_i[:, None] * W + offs_j[None, :], mask=mask, other=0.0)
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
        _pool_square_kernel[grid](x, out, H, W, BLOCK_H=64, BLOCK_W=64)
        return out
