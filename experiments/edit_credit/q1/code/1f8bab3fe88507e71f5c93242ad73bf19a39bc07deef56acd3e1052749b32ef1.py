import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(x_ptr, out_ptr,
                        C, H, W, kh, kw,
                        sh, sw,
                        BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    ph = tl.program_id(2)
    pw = tl.program_id(3)

    offs_h = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, 1)
    hmask = offs_h < H

    # rolled (circular) coordinates
    rh = (offs_h + sh) % H
    rw = (pw + sw) % W

    # gather the input tile [BLOCK_H, kh, kw]
    kh_idx = tl.arange(0, 16)
    kw_idx = tl.arange(0, 16)
    kmask = (kh_idx < kh) & (kw_idx < kw)

    x_base = x_ptr + (n * C + c) * H * W
    gather = tl.load(
        x_base + ((rh[:, None, None] + kh_idx[None, :, None]) % H) * W
        + ((rw[None, None, :] + kw_idx[None, None, :]) % W),
        mask=hmask[:, None, None] & kmask[None, :, :],
        other=0.0,
    )

    # reshape to [BLOCK_H, kh*kw] (row-major: kh major, kw minor)
    gather = tl.reshape(gather, (BLOCK_H, kh * kw))

    # output: [N, C*kh*kw, H*W]  channel-major
    o_base = out_ptr + n * (C * kh * kw * H * W)
    out_ptrs = o_base + c * (kh * kw * H * W) + offs_h[:, None] * W + pw
    tl.store(out_ptrs, gather, mask=hmask[:, None])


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
        sh = self.shift_amount
        sw = self.shift_amount

        out = torch.empty((N, C * kh * kw, H * W), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        grid = (N, C, triton.cdiv(H, BLOCK_H), W)
        _roll_unfold_kernel[grid](
            x, out, C, H, W, kh, kw, sh, sw,
            BLOCK_H=BLOCK_H,
        )
        return out
