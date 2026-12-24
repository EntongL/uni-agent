import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(X, W_, B_, Y,
                    Cin, C, Hin, H, Win, W,
                    PL, PR, eps,
                    BC: tl.constexpr):
    r = tl.program_id(0)          # row index in (B*H*W) space
    j = tl.arange(0, BC)          # 1D position along W, all vectors 1-D

    b = r // (H * W)
    rem = r - b * (H * W)
    h = rem // W
    w = rem - h * W

    # gather LN-input for this row (padded positions contribute 0)
    cin = j - PL
    inb = (cin >= 0) & (cin < Cin)
    s_in = (((b * Cin + cin) * Hin + h) * Win + w) * C + j
    xin = tl.load(X + s_in, mask=inb, other=0.0)

    # LayerNorm over C positions (padded -> 0), all scalar reductions
    n = tl.where(inb, 1.0, 0.0)
    cnt = tl.sum(n)
    s1 = tl.sum(xin * n)
    mean = s1 / cnt
    x2 = xin * n
    m2 = tl.sum(x2 * x2) / cnt
    var = m2 - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # affine: w/b indexed by (position - PL) % Cin  -> matches LN over padded C
    cinmod = (cin - PL) % Cin
    wt = tl.load(W_ + cinmod, mask=inb, other=0.0)
    bt = tl.load(B_ + cinmod, mask=inb, other=0.0)
    y = (xin - mean) * rstd * wt + bt

    # scatter to padded output (all C positions)
    s_out = ((b * C + h) * W + w) * C + j
    tl.store(Y + s_out, y, mask=(j < W))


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
        y = torch.empty((b, C, H, W), device=x.device, dtype=x.dtype)
        BC = triton.next_power_of_2(W)
        _zpad_ln_kernel[(b * H * W,)](
            x, self.weight, self.bias, y,
            cin, C, hin, H, win, W,
            PL, PR, self.eps,
            BC=BC,
        )
        return y
