import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    # x is (B, C, H, W) contiguous. out = tanh(roll(x, shifts=(1,2), dims=(2,3)))
    # out[bc,h,w] = tanh(x[bc, (h-1)%H, (w-2)%W])
    # Whole tensor is tiny; process it in a single masked vector op.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    bc = idx // (H * W)
    rem = idx % (H * W)
    h = rem // W
    w = rem % W
    sh = (h - 1) % H
    sw = (w - 2) % W
    src = bc * (H * W) + sh * W + sw
    vals = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + idx, tl.math.tanh(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        n = B * C * H * W
        block = 16
        grid = ((n + block - 1) // block,)
        _roll_tanh_kernel[grid](x, out, n, H, W, BLOCK=block)
        return out
