import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_fp32(x):
    # Exact sign of a float32 value: -1 if < 0, +1 if > 0, +0 if == 0.
    # fp32 has no negative zero, so +0.0 == 0.0 is exact for zero values.
    return tl.where(x < 0.0, tl.full((), -1.0, x.dtype),
                    tl.where(x > 0.0, tl.full((), 1.0, x.dtype),
                             tl.zeros((), x.dtype)))


@triton.jit
def _pad_sign_kernel(
    x_ptr, y_ptr,
    B, C, H, W, H2, W2,
    PT, PL,
    SRC_STRIDE_CH, SRC_STRIDE_R,
    DST_STRIDE_CH, DST_STRIDE_R,
    BLOCK: tl.constexpr,
):
    numel = B * C * H2 * W2
    num = tl.num_programs(0)

    # Fixed grid of programs; each loops tiles so every launch stays well under
    # the 65535 program limit while covering the whole (large) tensor.
    for start in tl.range(0, numel, num * BLOCK):
        off = start + tl.arange(0, BLOCK)

        mask = off < numel

        # padded (b, ch, r, c) from linear offset over (B, C, H2, W2)
        rch = H2 * W2
        chb = C * rch
        b = off // chb
        ch = (off % chb) // rch
        rr = (off % rch) // W2
        cc = off % W2

        # padded cell inside the (shifted) source region
        in_src = (rr >= PT) & (rr < PT + H) & (cc >= PL) & (cc < PL + W)

        # source coords for this padded cell (exact when in-source)
        sr = rr - PT
        sc = cc - PL

        # clamped, in-bounds source coords -> linear source index (never OOB)
        srr = tl.where(in_src, sr, 0)
        scc = tl.where(in_src, sc, 0)
        xoff = ((b * C + ch) * SRC_STRIDE_CH + srr) * SRC_STRIDE_R + scc

        load_mask = mask & in_src
        xv = tl.load(x_ptr + xoff, mask=load_mask, other=0.0)
        sv = _sign_fp32(xv)
        sv = tl.where(load_mask, sv, 0.0)   # padding -> exactly +0

        yoff = ((b * C + ch) * DST_STRIDE_CH + rr) * DST_STRIDE_R + cc
        tl.store(y_ptr + yoff, sv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        (pl, pr, pt, pb) = tuple(int(v) for v in value)
        self.pl = pl
        self.pr = pr
        self.pt = pt
        self.pb = pb

    def forward(self, x):
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.pt, self.pb, self.pl, self.pr
        H2 = H + pt + pb
        W2 = W + pl + pr

        y = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        y = y.contiguous()

        numel = B * C * H2 * W2
        BLOCK = 256
        grid = (256,)

        _pad_sign_kernel[grid](
            x, y,
            B, C, H, W, H2, W2,
            pt, pl,
            x.stride(1), x.stride(2),
            y.stride(1), y.stride(2),
            BLOCK=BLOCK,
        )
        return y
