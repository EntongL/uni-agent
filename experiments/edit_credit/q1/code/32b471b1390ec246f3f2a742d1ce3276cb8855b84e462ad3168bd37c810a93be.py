import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(Xp, Op,
                       N, C, H, W,
                       pv,
                       BLOCK_SIZE: tl.constexpr):
    """ConstantPad2d(padding=(2,2,2,2), value=pv) then torch.flip(x, [0, 1]).

    For x of shape (N, C, H, W) the spatial pad adds a 2-wide border to the
    height/width axes, and flip([0,1]) mirrors the first two axes.  The fused
    elementwise form written here is

        out[n, c, r, s]  =  x[n, c, H+1-r, W+1-s]   if 2 <= r < H+2 and 2 <= s < W+2
                          =  pv                       otherwise

    with r in [0, H+4), s in [0, W+4).  Each (n, c) plane of x is placed into
    its padded plane and flipped in height and width; the 2-wide border is the
    constant pad value.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * (H + 4) * (W + 4)
    mask = offs < total

    # linear -> (n, c, r, s) row-major, s fastest
    s = offs % (W + 4)
    t = offs // (W + 4)
    r = t % (H + 4)
    t = t // (H + 4)
    c = t % C
    n = t // C

    in_r = (r >= 2) & (r < H + 2)
    in_s = (s >= 2) & (s < W + 2)
    inside = in_r & in_s

    # flipped spatial index within the valid region
    rr = H + 1 - r
    ss = W + 1 - s
    xidx = (((n * C + c) * H + rr) * W + ss)

    val = tl.load(Xp + xidx, mask=inside & mask, other=0.0)
    val = tl.where(inside, val, pv)
    tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        dev = x.device
        pv = self.pv
        x = x.contiguous()

        out = torch.empty((N, C, H + 4, W + 4), dtype=x.dtype, device=dev)
        BLOCK_SIZE = 1024
        total = N * C * (H + 4) * (W + 4)
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad2d_flip_kernel[grid](x, out, N, C, H, W, pv, BLOCK_SIZE=BLOCK_SIZE)
        return out
