import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Cond, Out, Total, HW, W, shift0, shift1, BLOCK: tl.constexpr):
    cond = tl.load(Cond)
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    # torch.roll over dims (0,1) of a contiguous (B,H,W) tensor equals a flat
    # circular shift by shift0*H*W + shift1*W elements.
    delta = shift0 * HW + shift1 * W
    for base in range(0, Total, num * BLOCK):
        idx = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < Total
        src = (idx - delta) % Total
        val = tl.load(X + src, mask=mask, other=0.0)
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
            x, self.condition_tensor, out,
            B * H * W, H * W, W,
            self.shift[0], self.shift[1],
            BLOCK=BLOCK,
        )
        return out
