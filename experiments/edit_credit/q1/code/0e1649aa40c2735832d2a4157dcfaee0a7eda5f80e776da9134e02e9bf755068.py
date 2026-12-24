import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, width, height, BLOCK_W: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    # x shape: [batch, 1, height, width]; sum over dim=1 (the size-1 channel dim)
    base = x_ptr + row * height * width
    acc = tl.zeros([BLOCK_H, BLOCK_W], dtype=tl.float32)
    for h in range(0, height, BLOCK_H):
        for w in range(0, width, BLOCK_W):
            offs_h = h + tl.arange(0, BLOCK_H)
            offs_w = w + tl.arange(0, BLOCK_W)
            mask = (offs_h < height) & (offs_w < width)
            vals = tl.load(base + offs_h[:, None] * width + offs_w[None, :], mask=mask, other=0.0)
            acc += vals
    total = tl.sum(acc)
    result = tl.where(total > 0, total, total * 0.01)
    tl.store(out_ptr + row, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x: [batch, 1, height, width]
        batch = shape[0]
        height = shape[2]
        width = shape[3]
        out = torch.empty((batch, 1, 1, 1), dtype=x.dtype, device=x.device)
        block_w = _next_pow2(width)
        block_h = _next_pow2(height)
        _sum_leaky_relu_kernel[(batch,)](
            x, out, width, height,
            BLOCK_W=block_w, BLOCK_H=block_h,
        )
        return out
