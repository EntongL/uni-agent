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
    # grid: (num_h_tiles, C, batch)
    h_tile = tl.program_id(0)
    c = tl.program_id(1)
    b = tl.program_id(2)

    h0 = h_tile * BLOCK_H
    # output rows for this tile: h in [h0, h0+BLOCK_H), valid h in [0, H-KH)
    # each output row h corresponds to input row h + shift (rolled)
    # unfold: out[b, j, i, h, w] where j = c*kw + kw_idx
    # We compute for output spatial positions (h, w) with h in [0, H-KH), w in [0, W-KW)
    # out layout from F.unfold: [N, C*kh*kw, L] where L = (H-KH+1)*(W-KW+1)
    # index in L: h * (W-KW+1) + w

    out_w_len = width - kw + 1
    out_h_len = height - kh + 1

    # For this tile of output h rows
    h_off = tl.arange(0, BLOCK_H)
    h_pos = h0 + h_off  # output h position

    # input row = h_pos + shift  (because roll by shift means x[i] comes from x[i-shift])
    # torch.roll(x, shifts=s, dims=d): result[i] = x[(i - s) % size]
    # So rolled[h] = x[(h - shift) % H]
    in_h = (h_pos - shift) % height

    # For each of the kh kernel rows and kw kernel cols
    # out[b, c*kh+ki, c*kw+kj, h, w] = rolled[b, c, in_h + ki, (w - shift) % W + kj]
    # Wait: roll is applied to both dims 2 and 3 by shift_amount
    # rolled[h, w] = x[(h-shift)%H, (w-shift)%W]
    # unfold: out[..., h, w, ki, kj] = rolled[h+ki, w+kj]
    # So out[b, c*kh*kw + ki*kw + kj, h*out_w_len + w] = x[(h+ki-shift)%H, (w+kj-shift)%W]

    # We'll iterate over kernel positions and write to output
    # Output channel index: c * (kh*kw) + ki * kw + kj
    # For efficiency, process one (ki, kj) at a time, writing a BLOCK_H x BLOCK_W tile

    for ki in tl.range(0, kh):
        for kj in tl.range(0, kw):
            # input position
            src_h = (in_h + ki) % height  # = (h_pos + ki - shift) % height
            src_w_base = -shift + kj  # src_w = (w + src_w_base) % width

            # load BLOCK_H x BLOCK_W block from input
            w_off = tl.arange(0, BLOCK_W)
            w_pos = w_off  # output w position, 0..out_w_len-1
            src_w = (w_pos + src_w_base) % width

            # input pointer: x[b, c, src_h, src_w]
            # src_h varies per row (BLOCK_H), src_w varies per col (BLOCK_W)
            x_block = tl.load(
                x_ptr + ((b * C + c) * height + src_h[:, None]) * width + src_w[None, :]
            )

            # store to output: out[b, c*kh*kw + ki*kw + kj, h*out_w_len + w]
            out_channel = c * (kh * kw) + ki * kw + kj
            # output index: ((b * (C*kh*kw) + out_channel) * out_h_len + h_pos) * out_w_len + w_pos
            out_idx = ((b * (C * kh * kw) + out_channel) * out_h_len + h_pos)[:, None] * out_w_len + w_pos[None, :]

            # mask: h_pos < out_h_len and w_pos < out_w_len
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

        num_h_tiles = 1  # single tile covers all output h rows
        grid = (num_h_tiles, C, B)

        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            shift, kh, kw,
            C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
