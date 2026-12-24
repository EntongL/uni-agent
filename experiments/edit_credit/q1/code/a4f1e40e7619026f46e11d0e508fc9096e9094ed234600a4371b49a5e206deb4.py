import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(X, W_, B_, Y,
                    Bsz, Cin, C, Hin, H, Win, W,
                    PL, PR, eps,
                    BC: tl.constexpr):
    # one (b, h, w) per program; LN over padded C channels (padded -> 0)
    p = tl.program_id(0)
    b = p // (H * W)
    brem = p - b * (H * W)
    h0 = brem // W
    w0 = brem - h0 * W

    Xb = b * (Cin * Hin * Win)
    Yb = b * (C * H * W)

    # affine over padded C (padded positions -> 0); index w/b by (position-PL) % Cin
    cin = tl.arange(0, BC) - PL
    inb = (cin >= 0) & (cin < Cin)
    cinmod = (cin - PL) % Cin
    wt = tl.load(W_ + cinmod, mask=inb, other=0.0)
    bt = tl.load(B_ + cinmod, mask=inb, other=0.0)

    for h in tl.range(h0, H):
        for w in tl.range(w0, W):
            # 1-D LN-input row (length BC); padded positions contribute 0
            pos = (h * Win + w) * Cin + cin
            xin = tl.load(X + Xb + pos, mask=inb, other=0.0)

            cnt = tl.sum(tl.where(inb, 1.0, 0.0))
            s1 = tl.sum(tl.where(inb, xin, 0.0))
            mean = s1 / cnt
            x2 = tl.where(inb, xin, 0.0)
            m2 = tl.sum(x2 * x2)
            var = m2 / cnt - mean * mean
            rstd = 1.0 / tl.sqrt(var + eps)

            y = (xin - mean) * rstd * wt + bt
            tl.store(Y + Yb + (h * W + w) * C + cin, y, mask=(cin < C))


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(num_channels, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(num_channels, dtype=torch.float32))

    def forward(self, x):
        b, cin, hin, win = x.shape
        PL, PT, PR, PB = self.padding
        C = cin + PL + PR
        H = hin + PT + PB
        W = win + PL + PR
        x = x.contiguous()
        # canonical (B, C, H, W) output, matching the reference's transpose-back layout
        y = torch.empty((b, C, H, W), device=x.device, dtype=x.dtype)
        BC = triton.next_power_of_2(C)
        _zpad_ln_kernel[(b * H * W,)](
            x, self.weight, self.bias, y,
            b, cin, C, hin, H, win, W,
            PL, PR, self.eps,
            BC=BC,
        )
        return y
