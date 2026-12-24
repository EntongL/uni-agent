import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Fused bias-add + ReLU over a row-major activation tensor ----
# Logical layout: X viewed as (ROWS, COLS) where COLS == bias.numel().
# bias (COLS,) broadcasts across rows.  out = relu(x + bias).
# 2D grid: (row_blocks, col_blocks).  BLOCK_R/BLOCK_C are constexpr powers of
# two; out-of-range lanes are masked so any ROWS/COLS tile cleanly.
@triton.jit
def _bias_relu_kernel(
    X_ptr,       # *x
    BIAS_ptr,    # *bias, length COLS
    OUT_ptr,     # *out
    ROWS,        # i32
    COLS,        # i32 (contiguous trailing dim)
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = offs_r < ROWS
    c_mask = offs_c < COLS
    mask = r_mask[:, None] & c_mask[None, :]

    ptr_off = offs_r[:, None] * COLS + offs_c[None, :]
    x = tl.load(X_ptr + ptr_off, mask=mask, other=0.0)
    b = tl.load(BIAS_ptr + offs_c, mask=c_mask, other=0.0)
    y = tl.maximum(x + b[None, :], 0.0)   # ReLU
    tl.store(OUT_ptr + ptr_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        bias = self.bias
        xc = x.contiguous()
        cols = int(bias.numel())

        # Collapse leading dims into ROWS; trailing dim equals cols for this op.
        rows = int(xc.numel() // cols)
        xv = xc.view(rows, cols)
        ov = torch.empty_like(xv)

        BLOCK_R = 32
        # Column tile: next power of two >= cols (cols here is 64 -> 64).
        BLOCK_C = int(triton.next_power_of_2(cols))
        if BLOCK_C < 16:
            BLOCK_C = 16

        rblocks = triton.cdiv(rows, BLOCK_R)
        cblocks = triton.cdiv(cols, BLOCK_C)
        _bias_relu_kernel[(rblocks, cblocks)](
            xv, bias, ov, rows, cols,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return ov.view(xc.shape)


# ---- harness plumbing mirroring reference module scope ----
batch_size = 128
in_features = 64
bias_shape = (in_features,)


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [bias_shape]
