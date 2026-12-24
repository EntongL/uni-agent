import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Out, B, H, W, cond, shift0, shift1, BLOCK: tl.constexpr):
    # total elements
    total = B * H * W
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    # loop tiles
    for base in range(0, total, num * BLOCK):
        idx = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        # linear index -> (b, h, w)
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        x = tl.load(X + idx, mask=mask, other=0.0)
        x = tl.where(x > cond, x, cond)
        # destination: out[b, h, w] = x[(b - shift0) mod B, (h - shift1) mod H, w]
        src_b = (b - shift0) % B
        src_h = (h - shift1) % H
        src_w = w
        src_idx = src_b * (H * W) + src_h * W + src_w
        val = tl.load(X + src_idx, mask=mask, other=0.0)
        val = tl.where(val > cond, val, cond)
        tl.store(Out + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        BLOCK = 1024
        grid = (256,)
        _where_roll_kernel[grid](
            x, out, B, H, W,
            self.condition_tensor, self.shift[0], self.shift[1],
            BLOCK=BLOCK,
        )
        return out
