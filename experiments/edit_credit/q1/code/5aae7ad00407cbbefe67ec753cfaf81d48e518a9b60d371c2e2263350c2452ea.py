import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    X, Y,
    B, CS, CHS, OC,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # X: full contiguous (B, C, S); CS = C*S ; CHS = (C//2)*S ; OC = (C//2)*S
    # out col index rn in [0, OC): c = rn//S, s = rn%S  ->  c*S+s = rn
    # a = X[b, c, s]       flat = b*CS + rn
    # b_ = X[b, CH+c, s]   flat = b*CS + CHS + rn
    # Y[b, rn] flat = b*CHS + rn
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    brow = rm[:, None]
    col = rn[None, :]

    a_off = brow * CS + col
    b_off = brow * CS + CHS + col
    y_off = brow * CHS + col

    mask = (brow < B) & (col < OC)

    a = tl.load(X + a_off, mask=mask)
    bb = tl.load(X + b_off, mask=mask)
    out = tl.sigmoid(a) * bb
    tl.store(Y + y_off, out, mask=mask)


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
        OC = CH * S
        Y = torch.empty((B, OC), device=dev, dtype=x.dtype)

        BLOCK_M = 8
        BLOCK_N = 128
        grid_m = triton.cdiv(B, BLOCK_M)
        grid_n = triton.cdiv(OC, BLOCK_N)

        _glu_flatten_kernel[(grid_m, grid_n)](
            x, Y,
            B, CS, CHS, OC,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return Y
