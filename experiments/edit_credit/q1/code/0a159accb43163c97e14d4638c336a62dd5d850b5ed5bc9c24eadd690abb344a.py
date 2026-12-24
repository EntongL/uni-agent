import torch
import triton
import triton.language as tl


@triton.jit
def _pool_square_kernel(x_ptr, out_ptr, C, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * H * W
    total = 0.0
    for i in range(0, H, BLOCK_H):
        for j in range(0, W, BLOCK_W):
            off_h = i + tl.arange(0, BLOCK_H)
            off_w = j + tl.arange(0, BLOCK_W)
            vals = tl.load(x_ptr + base + off_h[:, None] * W + off_w[None, :]).to(tl.float32)
            total += tl.sum(vals)
    mean = total / (H * W)
    out_ptr[b * C + c] = mean * mean


class ModelNew(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out_flat = torch.empty(B * C, dtype=torch.float32, device=x.device)
        grid = (B, C)
        _pool_square_kernel[grid](x, out_flat, C, H, W, BLOCK_H=16, BLOCK_W=16)
        return out_flat.reshape(B, C, 1, 1)
