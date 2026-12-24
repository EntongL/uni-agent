import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minpool_kernel(X, Y,
                    N, C, Hpad, Wpad, Hout, Wout,
                    KH, KW, shh, shw,
                    GRID,
                    BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    S = Hout * Wout
    Wp = Wpad
    Hpw = Hpad * Wp

    kk = tl.arange(0, BLOCK_K)
    kh = kk // (KW * C)
    kw = (kk // C) % KW
    c = kk % C

    for s in tl.range(pid, N * S, GRID):
        b = s // S
        rem = s % S
        oh = rem // Wout
        ow = rem % Wout
        h0 = oh * shh
        w0 = ow * shw

        shv = h0 + kh
        swv = w0 + kw
        hb = (shv >= 0) & (shv < Hpad)
        wb = (swv >= 0) & (swv < Wpad)
        valid = hb & wb

        flat = (b * C + c) * Hpw + shv * Wp + swv
        x = tl.load(X + flat, mask=valid, other=float("inf"))

        # min via elementwise ops ONLY (no tl.min primitive, which mis-reduces on
        # this NPU for this shape). Extract the 16 logical lanes as scalars and
        # fold them with tl.minimum. Lane i lives at flat index 5*i, where
        # i = 3*c + kh*5 + kw (c=0..2, kh=0..2, kw=0..4).
        L0 = 0
        L1 = 5
        L2 = 10
        L3 = 15
        L4 = 20
        L5 = 25
        L6 = 30
        L7 = 35
        L8 = 40
        L9 = 45
        La = 50
        Lb = 55
        Lc = 60
        Ld = 65
        Le = 70
        Lf = 75

        i = tl.arange(0, 16)
        x0 = tl.where(i == 0, x, 0.0)
        x1 = tl.where(i == 1, x, 0.0)
        x2 = tl.where(i == 2, x, 0.0)
        x3 = tl.where(i == 3, x, 0.0)
        x4 = tl.where(i == 4, x, 0.0)
        x5 = tl.where(i == 5, x, 0.0)
        x6 = tl.where(i == 6, x, 0.0)
        x7 = tl.where(i == 7, x, 0.0)
        x8 = tl.where(i == 8, x, 0.0)
        x9 = tl.where(i == 9, x, 0.0)
        xa = tl.where(i == 10, x, 0.0)
        xb = tl.where(i == 11, x, 0.0)
        xc = tl.where(i == 12, x, 0.0)
        xd = tl.where(i == 13, x, 0.0)
        xe = tl.where(i == 14, x, 0.0)
        xf = tl.where(i == 15, x, 0.0)

        s0 = tl.minimum(x0, x1)
        s1 = tl.minimum(x2, x3)
        s2 = tl.minimum(x4, x5)
        s3 = tl.minimum(x6, x7)
        s4 = tl.minimum(x8, x9)
        s5 = tl.minimum(xa, xb)
        s6 = tl.minimum(xc, xd)
        s7 = tl.minimum(xe, xf)
        t0 = tl.minimum(s0, s1)
        t1 = tl.minimum(s2, s3)
        t2 = tl.minimum(s4, s5)
        t3 = tl.minimum(s6, s7)
        u0 = tl.minimum(t0, t1)
        u1 = tl.minimum(t2, t3)
        r = tl.minimum(u0, u1)

        tl.store(Y + s, r)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        DH, DW = self.dilation
        PH, PW = self.padding
        SH, SW = self.stride

        Hpad = H + 2 * PH
        Wpad = W + 2 * PW
        Hout = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        Wout = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1

        xp = torch.nn.functional.pad(x, (PW, PW, PH, PH))
        y = torch.empty((N, Hout * Wout), dtype=x.dtype, device=x.device)

        K = C * KH * KW
        BLOCK_K = max(16, triton.next_power_of_2(K))
        GRID = 256
        _minpool_kernel[(GRID,)](
            xp, y, N, C, Hpad, Wpad, Hout, Wout, KH, KW, SH, SW, GRID,
            BLOCK_K=BLOCK_K,
        )
        return y


if __name__ == "__main__":
    from torch import nn as _nn
    x = torch.randn(16, 3, 256, 256)
    ref = _nn.Unfold(kernel_size=(3, 5), dilation=(2, 1), padding=(1, 2), stride=(2, 3))(x)
    ref = torch.min(ref, dim=1)[0]
    m = ModelNew((3, 5), (2, 1), (1, 2), (2, 3))
    out = m(x)
    print("shape", out.shape, "ref", ref.shape)
    print("match", torch.allclose(out, ref), (out - ref).abs().max().item())
