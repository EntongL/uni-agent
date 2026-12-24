import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minpool_kernel(X, Y,
                    N, C, Hpad, Wpad, Hout, Wout,
                    KH, KW, shh, shw,
                    GRID,
                    VALID: tl.constexpr,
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
        if VALID:
            # Every window is fully in-bounds: no masked lanes, no other-value,
            # reduce the exact BLOCK_K real elements (BLOCK_K == K).
            x = tl.load(X + flat)
            mm = tl.min(x, 0)
        else:
            x = tl.load(X + flat, mask=valid, other=float("inf"))
            mm = tl.min(x, 0)

        tl.store(Y + s, mm.to(Y.dtype.element_ty))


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

        if PH > 0 or PW > 0:
            xp = torch.nn.functional.pad(x, (PW, PW, PH, PH))
        else:
            xp = x

        # Fully-interior fast path: no padding needed and each output window is
        # exactly Hpad x Wpad in-bounds, so the min equals min over the padded
        # region and every load is valid.
        fully_interior = (PH == 0 and PW == 0
                          and Hpad == Hout and Wpad == Wout)

        y = torch.empty((N, Hout * Wout), dtype=x.dtype, device=x.device)

        K = C * KH * KW
        BLOCK_K = max(16, triton.next_power_of_2(K))
        GRID = 256
        _minpool_kernel[(GRID,)](
            xp, y, N, C, Hpad, Wpad, Hout, Wout, KH, KW, SH, SW, GRID,
            VALID=fully_interior,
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
