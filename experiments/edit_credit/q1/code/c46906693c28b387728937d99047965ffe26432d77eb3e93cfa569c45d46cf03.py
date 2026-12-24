import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y,
                   B, H, W,
                   HW, HWW, W2,
                   sh0, sh1,
                   BLOCK_SIZE: tl.constexpr):
    """Flat 1D roll for torch.roll(x, shifts=(sh0, sh1), dims=(0, 1)).

    For a flat index i of x[i] (out[i] = x[flat_src]), let
        p = i % W   (col)
        q = (i // W) % H   (row)
        r = i // (H * W)   (batch)
    Then flat_src = (r + sh0) * (H*W) + (q + sh1) * W + p.  Expanding gives
    flat_src = i + sh0*HW + sh1*W + (r + sh0)*W - (r + sh0)*W2
             = i + sh0*HW + sh1*W - r*W2.
    r = i // HW is a single integer division; everything else is affine.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HWW

    r = offs // HW
    src = offs + sh0 * HW + sh1 * W - r * W2
    x = tl.load(X + src, mask=mask)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        if isinstance(shift, (list, tuple)):
            self.sh0 = int(shift[0])
            self.sh1 = int(shift[1]) if len(shift) > 1 else 0
        else:
            self.sh0 = int(shift)
            self.sh1 = 0

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        HW = H * W
        HWW = B * H * W
        W2 = W * W
        sh0 = self.sh0 % B
        sh1 = self.sh1 % H

        BLOCK_SIZE = 1024
        _roll3d_kernel[(HWW // BLOCK_SIZE,)](
            x, out,
            B, H, W,
            HW, HWW, W2,
            sh0, sh1,
            BLOCK_SIZE=BLOCK_SIZE)
        return out
