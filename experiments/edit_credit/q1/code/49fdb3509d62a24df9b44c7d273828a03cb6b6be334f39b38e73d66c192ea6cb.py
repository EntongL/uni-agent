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
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    batch = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)

    h_src = (h - shift) % height
    w_src = (w - shift) % width

    total_cols = channels * kh * kw
    # F.unfold output layout: [batch, total_cols, H_OUT * W_OUT]
    # out[batch, col, row] where row = h * W_OUT + w
    for col0 in range(0, total_cols):
        c = col0 // (kh * kw)
        rem = col0 % (kh * kw)
        ky = rem // kw
        kx = rem % kw
        sh = (h_src + ky) % height
        sw = (w_src + kx) % width
        vals = tl.load(x_ptr + batch * channels * height * width
                       + c * height * width
                       + sh[:, None] * width + sw[None, :])
        row = h[:, None] * W_OUT + w[None, :]
        # out is [batch, total_cols, H_OUT*W_OUT], so index = batch * total_cols * (H_OUT*W_OUT) + col0 * (H_OUT*W_OUT) + row
        tl.store(out_ptr + batch * total_cols * (H_OUT * W_OUT)
                 + col0 * (H_OUT * W_OUT) + row, vals)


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
        out = torch.empty((self.batch_size, total_cols, H_OUT * W_OUT),
                          device=x.device, dtype=x.dtype)
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (H_OUT // BLOCK_H, W_OUT // BLOCK_W, self.batch_size)
        _roll_unfold_kernel[grid](
            x, out,
            self.height, self.width, self.input_channels,
            self.shift_amount, kh, kw,
            H_OUT, W_OUT,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
