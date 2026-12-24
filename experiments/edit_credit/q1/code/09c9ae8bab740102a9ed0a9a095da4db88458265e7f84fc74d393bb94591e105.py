import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, cond, shift0, shift1,
                       B, H, W, n_elem,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # decompose linear index into (b, h, w)
    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    # torch.roll shifts each dim forward: out[b,h,w] = x[(b-s0)%B,(h-s1)%H,w]
    # y = where(x>cond, x, cond); out = roll(y, shifts=(s0,s1), dims=(0,1))
    sb = (b - shift0) % B
    sh = (h - shift1) % H

    src_lin = ((sb * H + sh) * W + w).to(tl.int64)
    src = tl.load(x_ptr + src_lin, mask=mask, other=0.0)
    res = tl.where(src > cond, src, cond)
    tl.store(out_ptr + offs.to(tl.int64), res, mask=mask)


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
            x, out, cond, shift0, shift1,
            B, H, W, n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
