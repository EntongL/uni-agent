import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minpool_kernel(Xp, Y,
                    N, Hout, Wout, Hpad, Wpad, C,
                    KH, KW,
                    shh, shw,
                    GRID,
                    BLOCK_C: tl.constexpr,
                    BLOCK_KH: tl.constexpr,
                    BLOCK_KW: tl.constexpr):
    pid = tl.program_id(0)
    S = Hout * Wout

    c = tl.arange(0, BLOCK_C)
    kh_idx = tl.arange(0, BLOCK_KH)
    kw_idx = tl.arange(0, BLOCK_KW)
    kh_b = tl.arange(0, BLOCK_KH)
    kw_b = tl.arange(0, BLOCK_KW)

    c_ok = c < C
    h_ok = kh_b < KH
    w_ok = kw_b < KW

    for s in tl.range(pid, N * S, GRID):
        b = s // S
        rem = s % S
        oh = rem // Wout
        ow = rem % Wout
        h0 = oh * shh
        w0 = ow * shw

        # bound masks from clean 1D vectors
        hb = (h0 + kh_b >= 0) & (h0 + kh_b < Hpad)
        wb = (w0 + kw_b >= 0) & (w0 + kw_b < Wpad)

        # gather indices (fresh 1D vars, only used to build the 3D offs)
        shv = h0 + kh_idx
        swv = w0 + kw_idx
        offs = c[:, None, None] * (Hpad * Wpad) + \
               shv[None, :, None] * Wpad + swv[None, None, :]
        valid = c_ok[:, None, None] & (h_ok & hb)[None, :, None] & (w_ok & wb)[None, None, :]
        x = tl.load(Xp + b * (C * Hpad * Wpad) + offs, mask=valid, other=float("inf"))

        m = tl.min(x, axis=1)  # [BLOCK_C, BLOCK_KW]
        m = tl.min(m, axis=0)  # [BLOCK_KW]

        yoff = b * S + rem + kw_idx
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

        GRID = 256
        _minpool_kernel[(GRID,)](
            xp, y, N, Hout, Wout, Hpad, Wpad, C, KH, KW, SH, SW, GRID,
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
