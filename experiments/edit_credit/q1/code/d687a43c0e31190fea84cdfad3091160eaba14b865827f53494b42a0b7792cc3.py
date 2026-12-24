import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw,
    shift,
    out_rows,
    L,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # each program handles one (c, p); loop over n
    c = tl.program_id(0)
    p = tl.program_id(1)

    row = p // out_rows
    col = p % out_rows

    j = tl.arange(0, BLOCK_H)
    i = tl.arange(0, BLOCK_W)

    # add H/W to guarantee non-negative dividend before modulo (robust wrap)
    src_y = (row + j - shift + H) % H
    src_x = (col + i - shift + W) % W

    for n in range(0, N):
        addr = ((n * C + c) * H + src_y[:, None]) * W + src_x[None, :]
        vals = tl.load(x_ptr + addr)
        out_addr = (n * (C * kh * kw) + c * (kh * kw) + j[:, None] * kw + i[None, :]) * L + p
        tl.store(out_ptr + out_addr, vals)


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
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        out_rows = W - kw + 1
        out_cols = H - kh + 1
        OUT_C = C * kh * kw
        L = out_rows * out_cols
        out = torch.empty((N, OUT_C, L), device=x.device, dtype=x.dtype)

        grid = (C, L)
        _roll_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw,
            self.shift_amount,
            out_rows,
            L,
            BLOCK_H=kh,
            BLOCK_W=kw,
            num_warps=1,
        )
        return out
