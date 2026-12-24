import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    X, OUT,
    B, C, H, W,
    H2, W2,
    PT, PL,
    BLOCK: tl.constexpr,
):
    # One program per (b, c, h2) output row; the whole padded row (width W2)
    # is one tile, so BLOCK == W2 (a power of two).
    pid = tl.program_id(0)
    h2 = pid % H2
    bc = pid // H2
    b = bc // C
    c = bc % C

    w2 = tl.arange(0, BLOCK)
    wmask = w2 < W2

    # Mirror the reference exactly: y = F.pad(x, value) with
    # value = (top, bottom, left, right) -> (left, right, top, bottom).
    src_h = h2 - PT
    src_w = w2 - PL
    valid = wmask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # x is contiguous (B, C, H, W); F.pad inserts 0.0 in the padding region.
    in_off = ((b * C + c) * H + src_h) * W + src_w
    xpad = tl.load(X + in_off, mask=valid, other=0.0)

    # torch.sign(x): x > 0 -> 1, x < 0 -> -1, otherwise (0, -0, nan) -> 0.
    # Using the float32 sign of xpad keeps the exact reference sign semantics
    # (including the signed-zero and nan cases).
    y = tl.sign(xpad)
    val = tl.where(valid, y, 0.0)

    out_off = ((b * C + c) * H2 + h2) * W2 + w2
    tl.store(OUT + out_off, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # F.pad(x, value) with value = (top, bottom, left, right) for a 4D tensor.
        self.PT = int(value[0])
        self.PB = int(value[1])
        self.PL = int(value[2])
        self.PR = int(value[3])

    def forward(self, x):
        B, C, H, W = x.shape
        PT, PB, PL, PR = self.PT, self.PB, self.PL, self.PR
        H2 = H + PT + PB
        W2 = W + PL + PR
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(W2)
        grid = (B * C * H2,)
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            H2, W2,
            PT, PL,
            BLOCK=BLOCK,
        )
        return out
