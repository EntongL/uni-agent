import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(x_ptr, out_ptr,
                   B, H, W,
                   SHIFT0, SHIFT1,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)
    # linear index -> (i, j, k)
    i = offs // (H * W)
    rem = offs - i * (H * W)
    j = rem // W
    k = rem - j * W
    # source (torch.roll semantics, negative shifts wrapped first)
    i0 = i - SHIFT0
    i0 = i0 % B
    j0 = j - SHIFT1
    j0 = j0 % H
    src = (i0 * H + j0) * W + k
    x = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        shift0 = self.shift[0]
        shift1 = self.shift[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll3d_kernel[grid](
            x, out,
            B, H, W,
            shift0, shift1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return [out]
