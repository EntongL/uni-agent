import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT,
                     R, S, C, D,
                     C_TILE,
                     BLOCK_RS: tl.constexpr):
    # Each program computes BLOCK_RS (contiguous row-major output elements
    # along dim1) x C_TILE (contiguous channels along dim2).  It reduces the
    # channel axis with tl.max(axis=0), applies log2, and writes keepdim=1.
    pid_r = tl.program_id(0)   # row (dim0)
    pid_s = tl.program_id(1)   # dim1 element index
    pid_c = tl.program_id(2)   # dim2 channel tile
    pid_d = tl.program_id(3)   # dim3 element index

    rs = pid_s + BLOCK_RS * tl.arange(0, BLOCK_RS)
    c = pid_c * C_TILE + tl.arange(0, C_TILE)
    c_full = pid_c * C_TILE + C_TILE  # full channel tile start for row stride

    # X[(r, s, c, d)]  base offset = (pid_r*S + s)*C*D + c*D + pid_d
    base = (pid_r * S + rs) * (C * D) + c * D + pid_d
    x_ptr = X + base

    acc = tl.full((BLOCK_RS,), float("-inf"), tl.float32)
    for _ in range(0, C, C_TILE):
        tile = tl.load(x_ptr)                      # [BLOCK_RS, C_TILE]
        rowmax = tl.max(tile, axis=1)              # [BLOCK_RS]
        acc = tl.maximum(acc, rowmax)
        x_ptr = x_ptr + C_TILE * D                 # advance to next channel tile

    r = tl.log2(acc)                               # [BLOCK_RS]

    # OUT[(r, s, 1, d)]  offset = (pid_r*S + s)*D + pid_d
    out_ptr = OUT + (pid_r * S + rs) * D + pid_d
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        R, S, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((R, S, 1, D), device=x.device, dtype=x.dtype)

        C_TILE = 32
        while C % C_TILE != 0:
            C_TILE //= 2
        if C_TILE < 1:
            C_TILE = 1

        BLOCK_RS = 1
        if S % 8 == 0:
            BLOCK_RS = 8
        elif S % 4 == 0:
            BLOCK_RS = 4
        elif S % 2 == 0:
            BLOCK_RS = 2

        grid = (R, S // BLOCK_RS, C // C_TILE, D)
        _max_log2_kernel[grid](x, out, R, S, C, D, C_TILE,
                               BLOCK_RS=BLOCK_RS)
        return out
