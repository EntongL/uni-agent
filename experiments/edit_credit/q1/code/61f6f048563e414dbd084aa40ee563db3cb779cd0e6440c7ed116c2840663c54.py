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
    # source row for each output row: out_row // R
    sr_vec = orow_vec // R
    # validity: output row within total_out = B*R
    total_out = B * R
    orow_valid = orow_vec < total_out
    sr_valid = orow_vec < total_out

    cc = tl.arange(0, BLK_C)
    c_valid = cc < C

    # 2D masks
    row_mask2d = orow_valid[:, None]
    col_mask2d = c_valid[None, :]
    mask = row_mask2d & col_mask2d

    # load tile from X: rows sr_vec (each repeated R times within BLOCK_OUT_ROW window)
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

        # choose block sizes
        BLK_C = triton.next_power_of_2(max(1, C))
        if BLK_C > 1024:
            BLK_C = 1024

        # BLOCK_OUT_ROW: number of output rows per program
        BLOCK_OUT_ROW = 8
        # ensure grid reasonable
        grid_rows = triton.cdiv(total_out, BLOCK_OUT_ROW)
        grid = (grid_rows,)

        _repeat_interleave_relu_kernel[grid](
            x, out,
            B, C, R,
            BLK_C=BLK_C,
            BLOCK_OUT_ROW=BLOCK_OUT_ROW,
        )
        return out
