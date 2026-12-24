import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(Xp, Out,
                     ROWS, HALF,
                     BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # Each program handles a tile of (BLOCK_R rows, BLOCK_C cols) in the output.
    # Output col j corresponds to input col j (gate 'a') and input col (HALF + j) (gate 'b').
    # Both halves are ceil()'d elementwise, then result = a * sigmoid(b).
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    c0 = pid_c * BLOCK_C

    r_off = r0 + tl.arange(0, BLOCK_R)          # output/input row index
    c_off = c0 + tl.arange(0, BLOCK_C)          # output col == left-half input col

    r_mask = r_off < ROWS
    c_mask = c_off < HALF
    mask2 = r_mask[:, None] & c_mask[None, :]

    in_row = r_off * (2 * HALF)                 # input row stride is 2*HALF

    # Pointers for a (left half) and b (right half).
    a_ptrs = Xp + in_row[:, None] + c_off[None, :]
    b_ptrs = Xp + in_row[:, None] + (HALF + c_off)[None, :]

    a = tl.load(a_ptrs, mask=mask2, other=0.0)
    b = tl.load(b_ptrs, mask=mask2, other=0.0)

    a = tl.ceil(a)
    b = tl.ceil(b)

    res = a * tl.sigmoid(b)

    out_ptrs = Out + r_off[:, None] * HALF + c_off[None, :]
    tl.store(out_ptrs, res, mask=mask2)


def _ceil_glu(x):
    x = x.contiguous()
    rows, cols = x.shape
    half = cols // 2

    out = torch.empty((rows, half), dtype=x.dtype, device=x.device)

    BLOCK_R = 8
    BLOCK_C = 32
    grid = (triton.cdiv(rows, BLOCK_R), triton.cdiv(half, BLOCK_C))
    _ceil_glu_kernel[grid](x, out, rows, half, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _ceil_glu(x)
