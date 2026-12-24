import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_zeropad_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
                       B, C, H, W, Hp, Wp,
                       pl, pr, pt, pb,
                       eps,
                       NPROG: tl.constexpr):
    # Padded spatial sizes come from ZeroPad2d unpacking:
    #   ZeroPad2d((pl, pr, pt, pb)) -> (left, right, top, bottom)
    #   Hp = H + left + right, Wp = W + top + bottom.
    #
    # The output is laid out as (B, C, Hp, Wp) contiguous, so each (b, h, w)
    # position is an independent per-position LayerNorm over the C channels.
    # The work item index is b*Hp*Wp + h*Wp + w (one per output plane), giving
    # exactly one work item per program (grid = total).  Every program reads
    # only scalars (no block tensor), so there is no block/scalar mixing and no
    # cross-lane reduce: mean and rstd are computed as running scalars via
    # Welford over the H*W spatial elements that are non-padded at (h, w).
    prog = tl.program_id(0)
    wper = Hp * Wp

    # per-(b,h,w) statistics, kept in scalars
    mean = 0.0
    m2 = 0.0
    csum = 0.0
    for h in range(pt, pt + H):
        for w in range(pl, pl + W):
            for c in tl.range(0, C):
                csum += tl.load(x_ptr + ((B * C + c) * H + h) * W + w)
            n1 = (h - pt) * Wp + (w - pl)
            xn = csum / C
            d = xn - mean
            mean += d / (n1 + 1)
            m2 += d * (xn - mean)
            csum = 0.0
    rstd = tl.rsqrt(m2 / (H * W) + eps)

    # locate this program's (b, h, w)
    b = prog // wper
    rem = prog - b * wper
    h = rem // Wp
    w = rem - h * Wp
    for c in tl.range(0, C):
        xv = tl.load(x_ptr + ((B * C + c) * H + h) * W + w)
        yv = (xv - mean) * rstd * tl.load(w_ptr + c) + tl.load(b_ptr + c)
        tl.store(y_ptr + ((B * C + c) * Hp + h) * Wp + w, yv)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("ln_weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("ln_bias", torch.zeros(num_channels, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pl, pr, pt, pb = self.padding
        Hp = H + pl + pr
        Wp = W + pt + pb

        y = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        # one program per (b, h, w) plane; NPROG passed as constexpr stride.
        NPROG = B * Hp * Wp
        _ln_zeropad_kernel[(NPROG,)](
            x, self.ln_weight, self.ln_bias, y,
            B, C, H, W, Hp, Wp,
            pl, pr, pt, pb,
            self.eps,
            NPROG,
        )
        return y
