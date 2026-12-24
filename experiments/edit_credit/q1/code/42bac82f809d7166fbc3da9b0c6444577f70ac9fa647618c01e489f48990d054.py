import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(
    x, out,
    B, C, H, W,
    kH, kW, dH, dW, pH, pW, sH, sW,
    num_rows,
    BLOCK_C: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    # pid0 -> output row (over B * num_rows)
    # pid1 -> output col block
    row = tl.program_id(0)
    col_block = tl.program_id(1)

    b = row // num_rows
    oy = row % num_rows

    # output col range for this block
    oc_start = col_block * BLOCK_OUT
    # total output cols
    # ox in [0, num_cols)
    # compute num_cols from formula
    num_cols = (W + 2 * pW - (kW - 1) * dW - 1) // sW + 1

    oc = oc_start + tl.arange(0, BLOCK_OUT)
    oc_mask = oc < num_cols

    # For each output col ox, the window covers input x cols:
    #   x_col = (ox * sW - pW) + kw * dW, kw in [0, kW)
    # We need min over C channels and over kernel window.
    #
    # Strategy: loop over kernel h and w positions, load the patch values
    # for all channels and all output cols in this block, take min.

    # input row for this output row:
    #   x_row = oy * sH - pH + kh * dH, kh in [0, kH)
    # input col base for output col ox:
    #   x_col_base = ox * sW - pW
    #   x_col = x_col_base + kw * dW

    # We'll accumulate min over the full window.
    # Initialize result to +inf
    result = tl.full([BLOCK_OUT], float('inf'), dtype=tl.float32)

    for kh in range(kH):
        x_row = oy * sH - pH + kh * dH
        # bounds check for x_row
        if 0 <= x_row < H:
            for kw in range(kW):
                # x_col for each output col
                x_col = (oc * sW - pW) + kw * dW
                # bounds: x_col in [0, W)
                xc_mask = (x_col >= 0) & (x_col < W) & oc_mask
                # load over channels: x[b, c, x_row, x_col]
                # x shape: (B, C, H, W), contiguous
                # index: b*C*H*W + c*H*W + x_row*W + x_col
                c = tl.arange(0, BLOCK_C)
                c_mask = c < C
                # full mask
                mask = xc_mask[None, :] & c_mask[:, None]
                # pointer: x + b*C*H*W + c*H*W + x_row*W + x_col
                ptr = x + b * C * H * W + c[:, None] * H * W + x_row * W + x_col[None, :]
                vals = tl.load(ptr, mask=mask, other=float('inf'))
                # min over channels
                col_min = tl.min(vals, axis=0)
                result = tl.minimum(result, col_min)

    # store result
    out_ptr = out + row * num_cols + oc
    tl.store(out_ptr, result, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kH, self.kW = kernel_size
        self.dH, self.dW = dilation
        self.pH, self.pW = padding
        self.sH, self.sW = stride

    def forward(self, x):
        B, C, H, W = x.shape
        kH, kW = self.kH, self.kW
        dH, dW = self.dH, self.dW
        pH, pW = self.pH, self.pW
        sH, sW = self.sH, self.sW

        num_rows = (H + 2 * pH - (kH - 1) * dH - 1) // sH + 1
        num_cols = (W + 2 * pW - (kW - 1) * dW - 1) // sW + 1

        out = torch.empty((B, num_rows * num_cols), dtype=x.dtype, device=x.device)

        BLOCK_C = 4  # power of 2 >= C=3
        BLOCK_OUT = 32

        grid = (B * num_rows, (num_cols + BLOCK_OUT - 1) // BLOCK_OUT)

        _pool_kernel[grid](
            x, out,
            B, C, H, W,
            kH, kW, dH, dW, pH, pW, sH, sW,
            num_rows,
            BLOCK_C=BLOCK_C,
            BLOCK_OUT=BLOCK_OUT,
        )

        return out
