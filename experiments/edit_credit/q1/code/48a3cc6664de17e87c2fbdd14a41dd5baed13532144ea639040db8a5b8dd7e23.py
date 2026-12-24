import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                         height, width,
                         shift, kh, kw,
                         C,
                         BLOCK_H: tl.constexpr,
                         BLOCK_W: tl.constexpr):
    # grid: (1, C, batch)
    c = tl.program_id(1)
    b = tl.program_id(2)

    out_w_len = width - kw + 1
    out_h_len = height - kh + 1

    h_off = tl.arange(0, BLOCK_H)
    h_pos = h_off  # output h position 0..out_h_len-1

    w_off = tl.arange(0, BLOCK_W)
    w_pos = w_off  # output w position 0..out_w_len-1

    for ki in tl.range(0, kh):
        for kj in tl.range(0, kw):
            # src_h = (h_pos + ki - shift) % height, with proper floor mod
            raw_h = h_pos + ki - shift
            src_h = raw_h % height
            src_h = tl.where(src_h < 0, src_h + height, src_h)

            # src_w = (w_pos + kj - shift) % width, with proper floor mod
            raw_w = w_pos + kj - shift
            src_w = raw_w % width
            src_w = tl.where(src_w < 0, src_w + width, src_w)

            # load BLOCK_H x BLOCK_W block from input
            x_block = tl.load(
                x_ptr + ((b * C + c) * height + src_h[:, None]) * width + src_w[None, :]
            )

            # store to output
            out_channel = c * (kh * kw) + ki * kw + kj
            out_idx = ((b * (C * kh * kw) + out_channel) * out_h_len + h_pos)[:, None] * out_w_len + w_pos[None, :]

            mask = (h_pos < out_h_len)[:, None] & (w_pos < out_w_len)[None, :]
            tl.store(out_ptr + out_idx, x_block, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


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
        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        shift = self.shift_amount
        out_h_len = H - kh + 1
        out_w_len = W - kw + 1

        out = torch.empty((B, C * kh * kw, out_h_len * out_w_len), device=x.device, dtype=x.dtype)

        BLOCK_H = _next_pow2(out_h_len)
        BLOCK_W = _next_pow2(out_w_len)

        grid = (1, C, B)

        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            shift, kh, kw,
            C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
