import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, cond, shift0, shift1,
                       B, H, W, n_elem, BLOCK_SIZE: tl.constexpr):
    # Single fused kernel:
    #   out[b,h,w] = where(clamped[(b-shift0)%B,(h-shift1)%H,w] > cond,
    #                       clamped[(b-shift0)%B,(h-shift1)%H,w], cond)
    #              = torch.roll(torch.where(x>cond,x,cond), (shift0,shift1), (0,1))
    # Each lane reads its own source element from `x` and clamps it inline, so
    # there is no cross-lane read-modify-write on the same source (which raced
    # and leaked garbage when the clamp was done as a separate in-place pass).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    sb = (b - shift0) % B
    sh = (h - shift1) % H
    src = ((sb * H + sh) * W + w).to(tl.int64)
    val = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + offs.to(tl.int64), tl.where(val > cond, val, cond), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        n_elem = B * H * W
        shift0 = int(self.shift[0]) % B
        shift1 = int(self.shift[1]) % H
        cond = float(self.condition_tensor)
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _where_roll_kernel[grid](
            x, out, cond, shift0, shift1, B, H, W, n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
