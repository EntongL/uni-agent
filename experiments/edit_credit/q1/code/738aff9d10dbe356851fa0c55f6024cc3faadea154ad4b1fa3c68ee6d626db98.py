import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(X_ptr, OUT_ptr,
                    B, C, H, W,
                    H_OUT, W_OUT,
                    padding_value,
                    BLOCK_SIZE: tl.constexpr):
    """
    Each program handles one (b, c, h_out) row and loops over w_out tiles.
    Output shape: (B, C, H+2, W+2)
    For interior: out[b,c,h,w] = exp(x[b,c,h-1,w-1])
    For border: out = padding_value
    """
    pid_bc = tl.program_id(0)  # index over B*C
    pid_h = tl.program_id(1)   # index over H_OUT rows

    b = pid_bc // C
    c = pid_bc % C

    # Determine if this output row is a border row
    is_border_row = (pid_h == 0) | (pid_h == H_OUT - 1)

    # Source row in x (only valid for interior rows)
    src_h = pid_h - 1  # h_out - 1

    # X base pointer for this (b, c, src_h)
    # x is (B, C, H, W) contiguous
    x_base = X_ptr + (pid_bc * H + src_h) * W

    # OUT base pointer for this (b, c, pid_h)
    # out is (B, C, H_OUT, W_OUT) contiguous
    out_base = OUT_ptr + (pid_bc * H_OUT + pid_h) * W_OUT

    # Loop over w_out in tiles
    for w_start in range(0, W_OUT, BLOCK_SIZE):
        w_offsets = w_start + tl.arange(0, BLOCK_SIZE)
        w_mask = w_offsets < W_OUT

        if is_border_row:
            # Entire row is padding_value
            vals = tl.full([BLOCK_SIZE], padding_value, dtype=X_ptr.dtype.element_ty)
        else:
            # Interior row: check if w is border
            is_border_col = (w_offsets == 0) | (w_offsets == W_OUT - 1)
            # Source w index
            src_w = w_offsets - 1
            src_mask = w_mask & ~is_border_col & (src_w >= 0) & (src_w < W)

            # Load and exp
            x_vals = tl.load(x_base + src_w, mask=src_mask, other=0.0)
            exp_vals = tl.exp(x_vals)

            # Where border col, use padding_value
            vals = tl.where(is_border_col, padding_value, exp_vals)

        tl.store(out_base + w_offsets, vals, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = H + 2
        W_OUT = W + 2

        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        # Grid: (B*C, H_OUT)
        grid = (B * C, H_OUT)
        _exp_pad_kernel[grid](
            x, out,
            B, C, H, W,
            H_OUT, W_OUT,
            self.padding_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
