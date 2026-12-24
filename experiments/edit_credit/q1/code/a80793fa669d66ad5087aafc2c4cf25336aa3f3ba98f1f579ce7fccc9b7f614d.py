import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    height, width, channels,
    shift, kh, kw,
    H_OUT, W_OUT,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    n_win = H_OUT * W_OUT
    out_base = pid * n_win
    # output columns: [channel * kh * kw + (ky * kw + kx)]
    # total columns = channels * kh * kw
    total_cols = channels * kh * kw
    for col0 in range(0, total_cols, BLOCK_OUT):
        col = col0 + tl.arange(0, BLOCK_OUT)
        col_mask = col < total_cols
        c = col // (kh * kw)
        rem = col % (kh * kw)
        ky = rem // kw
        kx = rem % kw
        # gather from rolled image
        # rolled value at (h, w) = x[(h - shift) mod H, (w - shift) mod W]
        # output row index r = h * W_OUT + w  (h in [0, H_OUT), w in [0, W_OUT))
        # h = r // W_OUT, w = r % W_OUT
        # source h_src = (h - shift) mod height, w_src = (w - shift) mod width
        rows = tl.arange(0, BLOCK_OUT)  # we process one output column, all rows
        # Actually we need all rows for this column. Let's restructure.
        pass


@triton.jit
def _roll_unfold_kernel_v2(
    x_ptr, out_ptr,
    height, width, channels,
    shift, kh, kw,
    H_OUT, W_OUT,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Grid: (H_OUT // BLOCK_H, W_OUT // BLOCK_W, batch)
    # Each program handles a BLOCK_H x BLOCK_W tile of output spatial positions
    # for one batch element, and writes all channels*kh*kw columns.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    batch = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    # output spatial positions
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)

    # source positions after roll
    h_src = (h - shift) % height
    w_src = (w - shift) % width

    # load the patch: for each (h, w) output position and each (ky, kx) kernel offset
    # we need x[batch, c, h_src + ky, w_src + kx] for all c
    # Output layout: out[batch, n_rows, channels * kh * kw]
    # where n_rows = H_OUT * W_OUT, row index = h * W_OUT + w
    # col index = c * kh * kw + ky * kw + kx

    total_cols = channels * kh * kw
    for col0 in range(0, total_cols):
        c = col0 // (kh * kw)
        rem = col0 % (kh * kw)
        ky = rem // kw
        kx = rem % kw
        # source coords
        sh = (h_src + ky) % height
        sw = (w_src + kx) % width
        # load: x[batch, c, sh, sw] for each (h, w) pair
        vals = tl.load(x_ptr + batch * channels * height * width
                       + c * height * width
                       + sh[:, None] * width + sw[None, :])
        # store to out[batch, row, col0]
        row = h * W_OUT + w
        tl.store(out_ptr + batch * (H_OUT * W_OUT) * total_cols
                 + row * total_cols + col0, vals)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        kh, kw = self.kernel_size
        H_OUT = self.height - kh + 1
        W_OUT = self.width - kw + 1
        total_cols = self.input_channels * kh * kw
        out = torch.empty((self.batch_size, H_OUT * W_OUT, total_cols),
                          device=x.device, dtype=x.dtype)
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (H_OUT // BLOCK_H, W_OUT // BLOCK_W, self.batch_size)
        _roll_unfold_kernel_v2[grid](
            x, out,
            self.height, self.width, self.input_channels,
            self.shift_amount, kh, kw,
            H_OUT, W_OUT,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
