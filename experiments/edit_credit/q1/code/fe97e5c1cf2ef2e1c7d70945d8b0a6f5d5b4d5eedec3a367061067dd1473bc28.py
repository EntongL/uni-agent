import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(x_ptr, out_ptr,
                   B, H, W,
                   SHIFT0, SHIFT1,
                   BLOCK_SIZE: tl.constexpr):
    # Canonical row-major decomposition of a 3D tensor (16,128,256) into (i,j,k),
    # then gather the torch.roll source: out[i,j,k] = x[(i-s0)%B,(j-s1)%H,k].
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    i = offs // (H * W)
    rem = offs - i * (H * W)
    j = rem // W
    k = rem - j * W

    i0 = (i - SHIFT0) % B
    j0 = (j - SHIFT1) % H
    src = (i0 * H + j0) * W + k

    x = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll3d_kernel[grid](
            x, out,
            B, H, W,
            self.shift[0], self.shift[1],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
