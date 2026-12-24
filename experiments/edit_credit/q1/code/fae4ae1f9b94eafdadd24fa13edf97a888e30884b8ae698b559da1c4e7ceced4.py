import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    X, Y,
    B, C, S, CH,
    CS, CHS,
    BS: tl.constexpr,
    BC: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pb_b = tl.program_id(0)
    pb_c = tl.program_id(1)
    pb_s = tl.program_id(2)

    off_b = pb_b * BS + tl.arange(0, BS)
    off_c = pb_c * BC + tl.arange(0, BC)
    off_s = pb_s * BLOCK_S + tl.arange(0, BLOCK_S)

    sb = off_b < B
    sc = off_c < CH
    ss = off_s < S
    mask3 = sb[:, None, None] & sc[None, :, None] & ss[None, None, :]

    a_off = off_b[:, None, None] * CS + off_c[None, :, None] * S + off_s[None, None, :]
    b_off = off_b[:, None, None] * CS + (CH + off_c)[None, :, None] * S + off_s[None, None, :]

    a = tl.load(X + a_off, mask=mask3)
    bv = tl.load(X + b_off, mask=mask3)

    sig = 1.0 / (1.0 + tl.exp(-a))
    val = sig * bv

    y_off = off_b[:, None, None] * CHS + off_c[None, :, None] * S + off_s[None, None, :]
    tl.store(Y + y_off, val, mask=mask3)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, C, S = x.shape
        CH = C // 2
        dev = x.device
        CS = C * S
        CHS = CH * S

        Y = torch.empty((B, CHS), device=dev, dtype=x.dtype)

        BS = 4
        BC = 8
        BLOCK_S = 64

        gb = triton.cdiv(B, BS)
        gc = triton.cdiv(CH, BC)
        gs = triton.cdiv(S, BLOCK_S)

        _glu_flatten_kernel[(gb, gc, gs)](
            x, Y,
            B, C, S, CH,
            CS, CHS,
            BS=BS,
            BC=BC,
            BLOCK_S=BLOCK_S,
        )
        return Y
