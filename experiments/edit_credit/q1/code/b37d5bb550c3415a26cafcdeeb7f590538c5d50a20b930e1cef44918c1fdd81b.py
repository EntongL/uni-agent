import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    Xa, Xb, Y,
    B, C, S, CH,
    nrow,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Xa: base pointer of x[:, :CH, :]  logical (b, c, s) at b*C*S + c*S + s
    # Xb: base pointer of x[:, CH:, :]  logical (b, c, s) at (x+CH*S) + b*C*S + c*S + s
    # Y: (B, CH*S)  y[b, c*S + s]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    b = offs_m
    c = offs_n // S
    s = offs_n % S

    base = b * (C * S) + s
    mask_m = (b < B) & (c < CH)

    ptr_a = Xa + base[:, None] + c[None, :] * S
    ptr_b = Xb + base[:, None] + c[None, :] * S

    a = tl.load(ptr_a, mask=mask_m[:, None])
    bb = tl.load(ptr_b, mask=mask_m[:, None])

    out = tl.sigmoid(a) * bb

    ybase = b * (CH * S) + offs_n
    tl.store(Y + ybase[:, None], out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, C, S = x.shape
        CH = C // 2
        dev = x.device

        xa = x[:, :CH, :]  # (B, CH, S) view, data_ptr = x.data_ptr()
        xb = x[:, CH:, :]  # (B, CH, S) view, data_ptr = x.data_ptr() + CH*S

        out_cols = CH * S
        Y = torch.empty((B, out_cols), device=dev, dtype=x.dtype)

        BLOCK_M = 8
        BLOCK_N = 128

        grid_m = triton.cdiv(B, BLOCK_M)
        grid_n = triton.cdiv(out_cols, BLOCK_N)

        _glu_flatten_kernel[(grid_m, grid_n)](
            xa, xb, Y,
            B, C, S, CH,
            B,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return Y
