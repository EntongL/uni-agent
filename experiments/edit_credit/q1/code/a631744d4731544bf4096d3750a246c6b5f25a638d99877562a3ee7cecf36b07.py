import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, Y,
    N, C, H, W,
    PW_L, PW_R, PH_T, PH_B,
    DIV,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C * H * W)
    rem = pid % (C * H * W)
    c = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    # source coordinates (inverse of padding)
    src_w = w - PW_L
    src_h = h - PH_T

    in_bounds = (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)

    offs = n * C * H * W + c * H * W + src_h * W + src_w
    mask = in_bounds
    val = tl.load(X + offs, mask=mask, other=0.0)

    # Reproduce torch.round(x / DIV) exactly. DIV is a power of two, so q = x / DIV
    # is an exact IEEE division (no rounding): q has an exact integer part f and an
    # exact fractional part frac in [0, 1). Casting f via a rounded float-to-int cast
    # yields round-half-to-even, so the tie (frac == 0.5) resolves to the even
    # neighbour exactly like torch.round (roundTiesToEven).
    q = val / DIV
    f = q.to(tl.int32)  # rounded (half-to-even) cast of the exact integer part
    frac = q - f.to(tl.float32)  # exact fractional part in [0, 1)
    is_up = (frac > 0.5) | ((frac == 0.5) & ((f & 1) != 0))
    rounded = f + is_up.to(tl.int32)
    val = rounded.to(tl.float32) * DIV
    tl.store(Y + pid, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        N, C, H, W = x.shape
        p0, p1, p2, p3 = self.pad_width
        DIV = float(self.rounding_divisor)

        # F.pad(x, (p0, p1, p2, p3)) pads W by (p0 left, p1 right) and H by (p2 top, p3 bottom).
        PW_L, PW_R = p0, p1
        PH_T, PH_B = p2, p3

        out_H = H + PH_T + PH_B
        out_W = W + PW_L + PW_R
        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        total = N * C * out_H * out_W
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _pad_round_kernel[grid](
            x, out,
            N, C, H, W,
            PW_L, PW_R, PH_T, PH_B,
            DIV,
            BLOCK=BLOCK,
        )
        return out
