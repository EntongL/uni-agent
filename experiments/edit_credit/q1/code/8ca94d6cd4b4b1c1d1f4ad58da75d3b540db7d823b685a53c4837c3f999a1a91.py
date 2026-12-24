import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    X, Y,
    B, C, S, CH,
    CS, CHS,
    BS, BC,
    BLOCK_S: tl.constexpr,
):
    # X (B, C, S) contiguous.  grid = (B_tiles, C_tiles, S_tiles)
    # one program handles b in [pb_b*BS, +BS), c in [pb_c*BC,+BC), s tile [pb_s*BS_S,+BS_S)
    # We fix BC=CH handled by grid_c = CH/BC ; here load a full (BC, BLOCK_S) tile per (b,c-block,s-block)
    pb_b = tl.program_id(0)
    pb_c = tl.program_id(1)
    pb_s = tl.program_id(2)

    off_b = pb_b * BS + tl.arange(0, BS)          # (BS,)
    off_c = pb_c * BC + tl.arange(0, BC)          # (BC,)
    off_s = pb_s * BLOCK_S + tl.arange(0, BLOCK_S)  # (BLOCK_S,)

    sb = off_b < B
    sc = off_c < CH
    ss = off_s < S
    mask3 = sb[:, None, None] & sc[None, :, None] & ss[None, None, :]

    # a = X[b, c, s]   flat = b*CS + c*S + s
    a_off = off_b[:, None, None] * CS + off_c[None, :, None] * S + off_s[None, None, :]
    # b_ = X[b, CH+c, s]
    b_off = off_b[:, None, None] * CS + (CH + off_c)[None, :, None] * S + off_s[None, None, :]

    a = tl.load(X + a_off, mask=mask3)
    bv = tl.load(X + b_off, mask=mask3)

    sig = 1.0 / (1.0 + tl.exp(-a))
    val = sig * bv

    # Y (B, CH*S): y[b, c*S + s] flat = b*CHS + c*S + s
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
            BS, BC,
            BLOCK_S=BLOCK_S,
        )
        return Y
