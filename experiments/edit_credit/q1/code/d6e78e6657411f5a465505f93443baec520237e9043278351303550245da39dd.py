import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    Xa, Xb, Y,
    B, CS, CHS, OC,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Xa base = x[:, :CH, :] ; element (b, col) col in [0, CH*S): flat x offset = b*(C*S) + col
    # Xb base = x[:, CH:, :] ; same col indexing (base already shifted by CH*S in host)
    # Y (B, CH*S) ; y[b, col] offset = b*(CH*S) + col
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # b index, (BLOCK_M,)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # col index, (BLOCK_N,)

    b_row = rm[:, None]                            # (BLOCK_M, 1)
    c_col = rn[None, :]                            # (1, BLOCK_N)

    in_off = b_row * CS + c_col
    y_off = b_row * CHS + c_col

    mask = (b_row < B) & (c_col < OC)              # (BLOCK_M, BLOCK_N)

    a = tl.load(Xa + in_off, mask=mask)
    bb = tl.load(Xb + in_off, mask=mask)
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

        xa = x[:, :CH, :]
        xb = x[:, CH:, :]

        CS = C * S
        CHS = CH * S
        OC = CH * S
        Y = torch.empty((B, OC), device=dev, dtype=x.dtype)

        BLOCK_M = 8
        BLOCK_N = 128
        grid_m = triton.cdiv(B, BLOCK_M)
        grid_n = triton.cdiv(OC, BLOCK_N)

        _glu_flatten_kernel[(grid_m, grid_n)](
            xa, xb, Y,
            B, CS, CHS, OC,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return Y
