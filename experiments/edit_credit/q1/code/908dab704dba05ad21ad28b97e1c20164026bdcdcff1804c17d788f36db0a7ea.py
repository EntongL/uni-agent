import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    x_ptr, out_ptr,
    B, C, S,
    HALF_C,
    OUT_COLS,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    # Decompose linear output index into (b, oc)
    b = offs // OUT_COLS
    oc = offs % OUT_COLS

    # Decompose oc into (c_idx, s_idx)
    c_idx = oc // S
    s_idx = oc % S

    # Input offsets: x has shape (B, C, S), contiguous
    a_off = b * (C * S) + c_idx * S + s_idx
    b_off = b * (C * S) + (c_idx + HALF_C) * S + s_idx

    a = tl.load(x_ptr + a_off, mask=mask)
    bv = tl.load(x_ptr + b_off, mask=mask)

    result = a * tl.sigmoid(bv)

    # Output is (B, OUT_COLS) contiguous, linear index = offs
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, S = x.shape
        HALF_C = C // 2
        OUT_COLS = HALF_C * S
        TOTAL = B * OUT_COLS

        out = torch.empty((B, OUT_COLS), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)

        _glu_flatten_kernel[grid](
            x, out,
            B, C, S,
            HALF_C,
            OUT_COLS,
            TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
