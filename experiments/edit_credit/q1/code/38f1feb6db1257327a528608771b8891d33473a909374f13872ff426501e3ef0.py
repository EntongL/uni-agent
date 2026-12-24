import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y,
                   B, H, W,
                   s0, s1,
                   BLOCK_W: tl.constexpr):
    """out[i,j,k] = x[(i - s0) mod B, (j - s1) mod H, k].

    3D tensor of shape (B, H, W); torch.roll(x, shifts=(s0,s1), dims=(0,1)).
    One program handles one row (i, j) and loops over W in BLOCK_W tiles.
    B, H, W are the runtime shape of x, so this is correct for any shape.
    """
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i = pid_i
    j = pid_j
    si = (i - s0) % B
    sj = (j - s1) % H

    src_base = X + (si * H + sj) * W
    dst_base = Y + (i * H + j) * W

    offs_w = tl.arange(0, BLOCK_W)
    for w0 in range(0, W, BLOCK_W):
        w = w0 + offs_w
        mask = w < W
        vals = tl.load(src_base + w, mask=mask)
        tl.store(dst_base + w, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_W = min(1024, max(1, W))
        grid = (B, H)
        _roll3d_kernel[grid](x, y, B, H, W, s0, s1, BLOCK_W=BLOCK_W)
        return y
