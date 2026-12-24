import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_maxpool_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    POOL_H, POOL_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_ph = tl.program_id(1)
    pid_pw = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C

    offs_h = pid_ph * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_pw * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = offs_h < POOL_H
    w_mask = offs_w < POOL_W
    valid = h_mask[:, None] & w_mask[None, :]

    base = (pid_n * C + pid_c) * H * W
    top_left = base + (2 * offs_h[:, None]) * W + (2 * offs_w[None, :])
    top_right = top_left + 1
    bot_left = top_left + W
    bot_right = top_left + W + 1

    in_mask = valid & (offs_h[:, None] * 2 + 1 < H) & (offs_w[None, :] * 2 + 1 < W)

    a = tl.load(x_ptr + top_left, mask=in_mask, other=float("-inf"))
    b = tl.load(x_ptr + top_right, mask=in_mask, other=float("-inf"))
    c = tl.load(x_ptr + bot_left, mask=in_mask, other=float("-inf"))
    d = tl.load(x_ptr + bot_right, mask=in_mask, other=float("-inf"))

    m = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    m = tl.maximum(m, 0.0)  # ReLU

    tl.store(
        out_ptr + (pid_n * C + pid_c) * POOL_H * POOL_W + offs_h[:, None] * POOL_W + offs_w[None, :],
        m,
        mask=valid,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        N, C, H, W = x.shape
        K = self.out_channels
        KH = KW = self.kernel_size
        sH = sW = self.stride
        p = self.padding
        opad = self.output_padding
        OUT_H = (H - 1) * sH - 2 * p + opad + KH
        OUT_W = (W - 1) * sW - 2 * p + opad + KW
        POOL_H = OUT_H // 2
        POOL_W = OUT_W // 2

        deconv = F.conv_transpose2d(
            x,
            self.deconv.weight,
            self.deconv.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
        )

        out = torch.empty((N, K, POOL_H, POOL_W), device=x.device, dtype=x.dtype)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N * K, triton.cdiv(POOL_H, BLOCK_H), triton.cdiv(POOL_W, BLOCK_W))
        _relu_maxpool_kernel[grid](
            deconv, out,
            N, K, OUT_H, OUT_W, POOL_H, POOL_W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
