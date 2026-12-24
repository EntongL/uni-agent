import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(XP, Y,
                        W: tl.constexpr,
                        C: tl.constexpr,
                        Wp: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    # one program = one (batch, h) row over BLOCK_W width columns.
    # XP is a padded input [B, C, H, Wp] so the vector load is fully in-bounds
    # and needs no `other`; the channel axis is reduced over the scalar `ci`
    # inside a static loop (every tensor stays 1-D -> no cross-rank broadcast).
    b = tl.program_id(0)
    h = tl.program_id(1)
    wid = tl.program_id(2)

    offs = tl.arange(0, BLOCK_W)              # [BW]
    wm = offs < W                             # [BW]
    base = ((b * tl.num_programs(1) + h) * Wp + wid * BLOCK_W) * C
    best = tl.load(XP + base + offs, mask=wm)
    bi = tl.zeros([BLOCK_W], tl.int32)
    for ci in tl.static_range(1, C):
        v = tl.load(XP + base + ci * Wp + offs, mask=wm)
        sel = v > best
        best = tl.where(sel, v, best)
        bi = tl.where(sel, tl.full([BLOCK_W], ci, tl.int32), bi)

    pi = 3.14159265358979323846264338327950288
    sa = tl.sin(pi * best)
    denom = pi * bi.to(tl.float32)
    s = tl.where(bi == 0, 1.0, sa / denom)

    yb = ((b * tl.num_programs(1) + h) * W + wid * BLOCK_W)
    tl.store(Y + yb + offs, s, mask=wm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        BLOCK_W = 128
        Wp = (W + BLOCK_W - 1) // BLOCK_W * BLOCK_W
        xp = torch.empty((B, C, H, Wp), device=x.device, dtype=x.dtype)
        xp[:, :, :, :W].copy_(x)
        yp = torch.empty((B, H, W + BLOCK_W - 1), device=x.device, dtype=x.dtype)
        _argmax_sinc_kernel[(B, H, triton.cdiv(W, BLOCK_W))](
            xp, yp, W=W, C=C, Wp=Wp, BLOCK_W=BLOCK_W)
        return yp[:, :, :W].contiguous()
