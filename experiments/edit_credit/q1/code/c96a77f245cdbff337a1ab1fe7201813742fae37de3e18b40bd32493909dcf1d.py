import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_bucketize_kernel(
    x_ptr,
    out_ptr,
    b_ptr,
    B, C, H, W,
    r, s,
    NB,
    nH, nW, nC,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    nWt = nW // BLOCK_W
    nHt = nH // BLOCK_H
    tiles_per_b = nHt * nWt
    total_tiles = B * tiles_per_b

    bidx = tl.arange(0, BLOCK_B)
    bmask = bidx < NB
    bv = tl.load(b_ptr + bidx, mask=bmask, other=float("inf"))

    # channel block: c0 = c // (r*s)
    c = tl.arange(0, BLOCK_C)
    c0 = c // (r * s)
    c_valid = c0 < nC

    for t in tl.range(pid, total_tiles, nprog):
        b0 = t // tiles_per_b
        rem = t % tiles_per_b
        h1 = rem // nWt
        w0 = rem % nWt

        # output spatial coords (3D broadcast bases)
        ho = (h1 * BLOCK_H + tl.arange(0, BLOCK_H))[:, None]   # (BLOCK_H, 1)
        wo = (w0 * BLOCK_W + tl.arange(0, BLOCK_W))[None, :]   # (1, BLOCK_W)

        # per-output-element source input coords
        rr = (ho % r)[:, :, None]      # (BLOCK_H, BLOCK_W, 1)
        ss = (wo % s)[None, :, None]   # (BLOCK_H, BLOCK_W, 1)
        hi = (ho // r)[:, :, None]     # (BLOCK_H, BLOCK_W, 1)
        wi = (wo // s)[None, :, None]  # (BLOCK_H, BLOCK_W, 1)

        # channel dim prepended
        c0b = c0[:, None, None]        # (BLOCK_C, 1, 1)
        cin = c0b * (r * s) + rr * s + ss   # (BLOCK_C, BLOCK_H, BLOCK_W)

        in_off = (b0 * C + cin) * (H * W) + hi * W + wi
        x = tl.load(x_ptr + in_off, mask=c_valid[:, None, None], other=0.0)

        # bucketize: count of boundaries strictly greater than x
        cnt = tl.sum((x[:, :, :, None] > bv[None, None, None, :]).to(tl.int64), axis=3)

        # output coords (BLOCK_C, BLOCK_H, BLOCK_W)
        out_off = (b0 * nC + c0b) * (nH * nW) + ho * nW + wo
        tl.store(out_ptr + out_off, cnt, mask=c_valid[:, None, None])


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, C, H, W = x.shape
        r = s = self.upscale_factor
        nC = C // (r * s)
        nH = H * r
        nW = W * s
        NB = self.boundaries.shape[0]

        out = torch.empty((B, nC, nH, nW), dtype=torch.int64, device=x.device)

        BLOCK_C = 4
        BLOCK_H = 8
        BLOCK_W = 8
        # Fixed power-of-2 boundary block >= NB (NB is small; 16 covers it).
        BLOCK_B = 16

        grid = (256,)
        _pixel_shuffle_bucketize_kernel[grid](
            x, out, self.boundaries,
            B, C, H, W, r, s, NB,
            nH, nW, nC,
            BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_B=BLOCK_B,
        )
        return out
