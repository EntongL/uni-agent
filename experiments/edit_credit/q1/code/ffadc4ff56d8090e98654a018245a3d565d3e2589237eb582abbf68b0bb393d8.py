import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, OUT,
                     N, C, H, W, OH, OW,
                     pt, pb, pl, pr,
                     total,
                     BLOCK_SIZE: tl.constexpr):
    # Canonical elementwise layout: each linear output index -> (n, c, oh, ow)
    # via div/mod (NCHW contiguous).  A fixed grid of programs loops tiles with
    # tl.num_programs(0); total % (num_programs*BLOCK_SIZE) != 0 guarantees every
    # program executes a full tile (no tail-skip), so the whole tensor is covered.
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK_SIZE

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    o = offs
    ow = o % OW
    o2 = o // OW
    oh = o2 % OH
    o2 = o2 // OH
    c = o2 % C
    n = o2 // C

    # source coord = out coord - pad; valid only inside the source tensor
    sw = ow - pl
    sh = oh - pt
    valid = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H) & mask

    xoff = ((n * C + c) * H + sh) * W + sw
    xoff = tl.where(valid, xoff, 0)
    x = tl.load(X + xoff, mask=valid)
    y = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    y = tl.where(valid, y, 0.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # value = (pad_left, pad_right, pad_top, pad_bottom)  (last-first order)
        pl, pr, pt, pb = value
        self.pl = pl
        self.pr = pr
        self.pt = pt
        self.pb = pb

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H + self.pt + self.pb
        OW = W + self.pl + self.pr
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW

        BLOCK_SIZE = 256
        # fixed grid of 256 programs (prescribed); loop tiles with num_programs(0)
        _pad_sign_kernel[(256,)](
            x, out,
            N, C, H, W, OH, OW,
            self.pt, self.pb, self.pl, self.pr,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
