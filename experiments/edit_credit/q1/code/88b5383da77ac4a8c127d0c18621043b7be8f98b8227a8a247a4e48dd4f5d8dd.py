import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(Xp, Op,
                       N, C, H, W,
                       pv,
                       FLIP_NC: tl.constexpr,
                       FLIP_HW: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    """Fuse ConstantPad2d(padding=(2,2,2,2), value=pv) then torch.flip(x, [0,1]).

    x has shape (N, C, H, W); the reference returns
        x_pad = constant_pad2d(x, (2,2,2,2), pv)   # shape (N, C, H+4, W+4)
        out   = flip(x_pad, [0, 1])
    i.e. out[n, c, r, s] = x_pad[N-1-n, C-1-c, r, s]  (spatial axes NOT flipped).

    Substituting the pad:
        out[n, c, r, s] = x[N-1-n, C-1-c, r-2, s-2]  if 2<=r<H+2 and 2<=s<W+2
                         = pv                          otherwise
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * (H + 4) * (W + 4)
    mask = offs < total

    s = offs % (W + 4)
    t = offs // (W + 4)
    r = t % (H + 4)
    t = t // (H + 4)
    c = t % C
    n = t // C

    in_r = (r >= 2) & (r < H + 2)
    in_s = (s >= 2) & (s < W + 2)
    inside = in_r & in_s

    if FLIP_NC:
        nn_ = N - 1 - n
        cc_ = C - 1 - c
    else:
        nn_ = n
        cc_ = c

    if FLIP_HW:
        rr = H + 1 - r
        ss = W + 1 - s
    else:
        rr = r - 2
        ss = s - 2
    xidx = (((nn_ * C + cc_) * H + rr) * W + ss)

    val = tl.load(Xp + xidx, mask=inside & mask, other=0.0)
    val = tl.where(inside, val, pv)
    tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((N, C, H + 4, W + 4), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N * C * (H + 4) * (W + 4), BLOCK_SIZE),)
        # torch.flip(x, [0,1]) flips only the first two axes (batch, channel);
        # the spatial axes of the padded tensor pass through unflipped.
        _pad2d_flip_kernel[grid](x, out, N, C, H, W, self.pv,
                                 FLIP_NC=True, FLIP_HW=False,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
