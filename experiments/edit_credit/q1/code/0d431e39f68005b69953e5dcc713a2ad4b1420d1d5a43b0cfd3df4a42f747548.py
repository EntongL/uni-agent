import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minpool_kernel(Xp, Y,
                    N, Hout, Wout, Hpad, Wpad, C,
                    KH, KW,
                    shh, shw,
                    BLOCK_C: tl.constexpr,
                    BLOCK_KH: tl.constexpr,
                    BLOCK_KW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (Hout * Wout)
    rem = pid % (Hout * Wout)
    oh = rem // Wout
    ow = rem % Wout

    h0 = oh * shh
    w0 = ow * shw

    c = tl.arange(0, BLOCK_C)
    kh = tl.arange(0, BLOCK_KH)
    kw = tl.arange(0, BLOCK_KW)

    # 1D bound masks computed from clean 1D vectors
    c_ok = c < C
    h_ok = kh < KH
    w_ok = kw < KW
    src_h = h0 + kh
    src_w = w0 + kw
    hb = (src_h >= 0) & (src_h < Hpad)
    wb = (src_w >= 0) & (src_w < Wpad)

    # Xp layout: [N, C, Hpad, Wpad]
    base = Xp + b * (C * Hpad * Wpad)
    offs = c[:, None, None] * (Hpad * Wpad) + \
           src_h[None, :, None] * Wpad + src_w[None, None, :]

    valid = c_ok[:, None, None] & (h_ok & hb)[None, :, None] & (w_ok & wb)[None, None, :]
    x = tl.load(base + offs, mask=valid, other=float("inf"))

    # min over C, KH, KW -> [KW]
    m = tl.min(x, axis=1)  # [BLOCK_C, BLOCK_KW]
    m = tl.min(m, axis=0)  # [BLOCK_KW]

    yoff = b * (Hout * Wout) + oh * Wout + ow + kw
    tl.store(Y + yoff, m, mask=w_ok)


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

        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_KH = triton.next_power_of_2(KH)
        BLOCK_KW = triton.next_power_of_2(KW)

        _minpool_kernel[(N * Hout * Wout,)](
            xp, y, N, Hout, Wout, Hpad, Wpad, C, KH, KW, SH, SW,
            BLOCK_C=BLOCK_C, BLOCK_KH=BLOCK_KH, BLOCK_KW=BLOCK_KW,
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
