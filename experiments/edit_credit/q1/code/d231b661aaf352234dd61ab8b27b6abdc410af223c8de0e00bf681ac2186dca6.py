import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Cond, Out, B, H, W, shift0, shift1, BLOCK: tl.constexpr):
    cond = tl.load(Cond)
    total = B * H * W
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(0, total, num * BLOCK):
        idx = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        # destination: out[b, h, w] = clamped x[(b - shift0) mod B, (h - shift1) mod H, w]
        src_b = (b - shift0) % B
        src_h = (h - shift1) % H
        src_idx = src_b * (H * W) + src_h * W + w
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
            x, self.condition_tensor, out, B, H, W,
            self.shift[0], self.shift[1],
            BLOCK=BLOCK,
        )
        return out
