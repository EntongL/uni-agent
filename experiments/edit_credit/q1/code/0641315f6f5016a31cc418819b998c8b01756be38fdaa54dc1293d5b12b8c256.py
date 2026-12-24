import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, s0, s1, B, H, W, n_elem, BLOCK_SIZE: tl.constexpr):
    # y[b,h,w] = x[(b-s0)%B, (h-s1)%H, w]   (torch.roll, shifts=(s0,s1), dims=(0,1))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    w = offs % W
    t = offs // W
    h = t % H
    b = t // H

    sb = (b - s0) % B
    sh = (h - s1) % H
    src = ((sb * H + sh) * W + w).to(tl.int64)
    val = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(y_ptr + offs.to(tl.int64), val, mask=mask)


@triton.jit
def _where_kernel(y_ptr, o_ptr, cond, n_elem, BLOCK_SIZE: tl.constexpr):
    # o[i] = where(y[i] > cond, y[i], cond)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    val = tl.load(y_ptr + offs.to(tl.int64), mask=mask, other=0.0)
    tl.store(o_ptr + offs.to(tl.int64), tl.where(val > cond, val, cond), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        n_elem = B * H * W
        s0 = int(self.shift[0]) % B
        s1 = int(self.shift[1]) % H
        cond = float(self.condition_tensor)
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _roll_kernel[grid](x, y, s0, s1, B, H, W, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        _where_kernel[grid](y, out, cond, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
