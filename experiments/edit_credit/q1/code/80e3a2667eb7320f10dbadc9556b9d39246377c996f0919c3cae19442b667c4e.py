import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_zeropad_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
                       B, C, H, W, Hp, Wp,
                       pl, pr, pt, pb,
                       eps,
                       NPROG,
                       BC: tl.constexpr):
    # Padded spatial sizes come from ZeroPad2d unpacking:
    #   ZeroPad2d((pl, pr, pt, pb)) -> (left, right, top, bottom)
    #   Hp = H + left + right, Wp = W + top + bottom.
    #
    # Each program owns one spatial location (h, w) of the padded output and
    # computes the per-(b,h,w) LayerNorm over the C channels, writing straight
    # into the (B, C, Hp, Wp) layout.  A fixed grid of NPROG programs loops
    # over spatial tiles with tl.num_programs(0); every program uses a
    # different (h, w) tile (stride = NPROG) so each output element is written
    # exactly once.  No intermediate permute/reshape/view.
    prog = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs = tl.arange(0, BC)
    cmask = offs < C

    # per-(b,h,w) statistics, kept in scalars (no cross-lane reduce needed)
    mean = 0.0
    m2 = 0.0
    csum = 0.0

    for h in range(pt, pt + H):
        for w in range(pl, pl + W):
            for c in tl.range(0, C):
                xv = tl.load(x_ptr + ((B * C + c) * H + h) * W + w)
                csum += xv
            # Welford update (running count = (h - pt) * Wp + (w - pl) + 1)
            n1 = (h - pt) * Wp + (w - pl)
            xn = csum / C
            d = xn - mean
            mean += d / (n1 + 1)
            m2 += d * (xn - mean)
            csum = 0.0

    rstd = tl.rsqrt(m2 / (H * W) + eps)

    for h in range(pt, pt + H):
        for w in range(pl, pl + W):
            wt = tl.load(w_ptr + offs, mask=cmask, other=0.0)
            bt = tl.load(b_ptr + offs, mask=cmask, other=0.0)
            for c in tl.range(0, C):
                xv = tl.load(x_ptr + ((B * C + c) * H + h) * W + w)
                yv = (xv - mean) * rstd * wt + bt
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

        y = torch.zeros((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        # fixed grid of 256 programs, looping spatial tiles via num_programs
        NPROG = 256
        BC = max(8, triton.next_power_of_2(C))
        _ln_zeropad_kernel[(NPROG,)](
            x, self.ln_weight, self.ln_bias, y,
            B, C, H, W, Hp, Wp,
            pl, pr, pt, pb,
            self.eps,
            NPROG,
            BC=BC,
        )
        return y
