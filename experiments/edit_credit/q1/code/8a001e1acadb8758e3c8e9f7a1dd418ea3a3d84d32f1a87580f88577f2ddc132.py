import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(
    X_ptr, O_ptr,
    B, C, R,
    BLK_C: tl.constexpr,
    BLOCK_OUT_ROW: tl.constexpr,
):
    pid = tl.program_id(0)
    out_row_start = pid * BLOCK_OUT_ROW

    orow_vec = out_row_start + tl.arange(0, BLOCK_OUT_ROW)
    # source row for each output row: out_row // R (repeat_interleave on dim 0)
    sr_vec = orow_vec // R

    total_out = B * R
    orow_valid = orow_vec < total_out

    cc = tl.arange(0, BLK_C)
    c_valid = cc < C

    mask = orow_valid[:, None] & c_valid[None, :]

    # load tile from X: each output row maps to source row sr_vec
    x_ptrs = X_ptr + sr_vec[:, None].to(tl.int64) * C + cc[None, :]
    x_tile = tl.load(x_ptrs, mask=mask, other=0.0)

    y_tile = tl.maximum(x_tile, 0.0)

    o_ptrs = O_ptr + orow_vec[:, None].to(tl.int64) * C + cc[None, :]
    tl.store(o_ptrs, y_tile, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1] if x.dim() > 1 else 1
        R = self.repeat_times
        total_out = B * R

        out = torch.empty((total_out, C), device=x.device, dtype=x.dtype)

        # C is a fixed positive compile-shape column count (256 here); next_power_of_2 is idempotent on powers of two.
        BLK_C = triton.next_power_of_2(C)

        # number of output rows handled per program
        BLOCK_OUT_ROW = 8

        grid_rows = (total_out + BLOCK_OUT_ROW - 1) // BLOCK_OUT_ROW
        grid = (grid_rows,)

        _repeat_interleave_relu_kernel[grid](
            x, out,
            B, C, R,
            BLK_C=BLK_C,
            BLOCK_OUT_ROW=BLOCK_OUT_ROW,
        )
        return out
