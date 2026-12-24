import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, cl_ptr, cond, n_elem, BLOCK_SIZE: tl.constexpr):
    # Phase 1: materialize clamped = where(x > cond, x, cond) into a separate
    # buffer.  Keeping this out of the gather pass below avoids a single-pass
    # read-modify-write on `x` (a rolled source element is read and written to
    # several flat positions, which can race and leak the mask-fill / garbage).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(cl_ptr + offs, tl.where(val > cond, val, cond), mask=mask)


@triton.jit
def _roll_kernel(cl_ptr, out_ptr, B, H, W, n_elem,
                 shift0, shift1, BLOCK_SIZE: tl.constexpr):
    # Phase 2: out[b,h,w] = clamped[(b-shift0)%B, (h-shift1)%H, w]
    # == torch.roll(clamped, shifts=(shift0, shift1), dims=(0, 1)).
    # Reads only from `cl` and writes only to `out`, so there is no
    # read-modify-write and no cross-lane race on the same flat offset.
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
    val = tl.load(cl_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + offs.to(tl.int64), val, mask=mask)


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
        clamped = torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _clamp_kernel[grid](x, clamped, cond, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        _roll_kernel[grid](clamped, out, B, H, W, n_elem, shift0, shift1,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
