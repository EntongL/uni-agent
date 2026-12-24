import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y,
                   B, H, W,
                   s0, s1,
                   BLOCK_SIZE: tl.constexpr):
    """out[i,j,k] = x[(i - s0) mod B, (j - s1) mod H, k].

    3D tensor of shape (B, H, W); roll along dims 0 and 1 by s0 and s1.
    Each program handles one contiguous chunk of the last (W) dimension.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Map flat index -> (i, j, k).
    iw = offs % W
    ijw = offs // W
    j = ijw % H
    i = ijw // H

    si = (i - s0) % B
    sj = (j - s1) % H

    src = (si * H + sj) * W + iw
    vals = tl.load(X + src)
    tl.store(Y + offs, vals)


def _roll_triton(x, shift0, shift1):
    B, H, W = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = 256
    grid = (B * H * W // BLOCK_SIZE,)
    _roll3d_kernel[grid](
        x, y, B, H, W, shift0, shift1, BLOCK_SIZE=BLOCK_SIZE
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        if x.dim() == 3:
            return _roll_triton(x, s0, s1)
        # Fallback for unexpected rank: per-dim wrap.
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (B * H * W // BLOCK_SIZE,)
        _roll3d_kernel[grid](x, y, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
