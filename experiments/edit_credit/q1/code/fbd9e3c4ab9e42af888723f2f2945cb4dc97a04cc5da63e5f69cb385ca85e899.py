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
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    p = tl.program_id(1)

    out_cols = H - kh + 1
    oy = p // out_rows
    ox = p % out_rows

    j = tl.arange(0, BLOCK_H)
    i = tl.arange(0, BLOCK_W)

    src_y = (oy + j - shift) % H
    src_x = (ox + i - shift) % W

    L = out_cols * out_rows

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
        out = torch.empty((N, OUT_C, out_rows * out_cols), device=x.device, dtype=x.dtype)

        grid = (C, out_cols * out_rows)
        _roll_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw,
            self.shift_amount,
            out_rows,
            BLOCK_H=kh,
            BLOCK_W=kw,
            num_warps=1,
        )
        return out
