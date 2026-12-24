import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, C_out, H_in, W_in, H_out, W_out,
    KH, KW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_ht = tl.program_id(1)
    pid_wt = tl.program_id(2)

    # Decompose pid_nc into n and oc
    pid_n = pid_nc // C_out
    pid_oc = pid_nc % C_out

    # Output spatial tile positions
    offs_h = pid_ht * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_wt * BLOCK_W + tl.arange(0, BLOCK_W)

    # Accumulator: (BLOCK_H, BLOCK_W)
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    for ic in range(C_in):
        for kh in range(KH):
            for kw in range(KW):
                # Input positions
                in_h = offs_h * stride_h + kh * dil_h - pad_h
                in_w = offs_w * stride_w + kw * dil_w - pad_w

                # Bounds check
                mask_h = (in_h >= 0) & (in_h < H_in)
                mask_w = (in_w >= 0) & (in_w < W_in)
                mask_2d = mask_h[:, None] & mask_w[None, :]

                # x is (N, C_in, H_in, W_in) contiguous
                x_ptrs = x_ptr + pid_n * C_in * H_in * W_in \
                          + ic * H_in * W_in \
                          + in_h[:, None] * W_in \
                          + in_w[None, :]

                # weight is (C_out, C_in, KH, KW)
                w_val = tl.load(w_ptr + pid_oc * C_in * KH * KW + ic * KH * KW + kh * KW + kw)

                x_val = tl.load(x_ptrs, mask=mask_2d, other=0.0)
                acc += x_val * w_val

    # Add bias
    b_val = tl.load(b_ptr + pid_oc)
    acc += b_val

    # Clamp to [0, 1]
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 1.0)

    # Store: out is (N, C_out, H_out, W_out)
    out_ptrs = out_ptr + pid_n * C_out * H_out * W_out \
                + pid_oc * H_out * W_out \
                + offs_h[:, None] * W_out \
                + offs_w[None, :]

    mask_out = (offs_h[:, None] < H_out) & (offs_w[None, :] < W_out)
    tl.store(out_ptrs, acc, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, tuple):
            self.stride_h, self.stride_w = stride
        else:
            self.stride_h = self.stride_w = stride
        if isinstance(padding, tuple):
            self.pad_h, self.pad_w = padding
        else:
            self.pad_h = self.pad_w = padding
        if isinstance(dilation, tuple):
            self.dil_h, self.dil_w = dilation
        else:
            self.dil_h = self.dil_w = dilation
        self.has_bias = bias
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        KH, KW = self.kh, self.kw
        sh, sw = self.stride_h, self.stride_w
        ph, pw = self.pad_h, self.pad_w
        dh, dw = self.dil_h, self.dil_w

        H_out = (H_in + 2 * ph - dh * (KH - 1) - 1) // sh + 1
        W_out = (W_in + 2 * pw - dw * (KW - 1) - 1) // sw + 1

        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

        weight = self.conv2d.weight  # (C_out, C_in, KH, KW)
        if self.has_bias:
            bias_t = self.conv2d.bias  # (C_out,)
        else:
            bias_t = torch.zeros(C_out, device=x.device, dtype=x.dtype)

        # Choose block sizes to keep total grid <= 65535
        # N*C_out * cdiv(H_out, BH) * cdiv(W_out, BW) <= 65535
        # 1024 * cdiv(256,BH) * cdiv(256,BW) <= 65535
        # cdiv(256,BH) * cdiv(256,BW) <= 64
        # BH=32, BW=64: 8 * 4 = 32, total = 32768
        # BH=32, BW=32: 8 * 8 = 64, total = 65536 (too high)
        # BH=64, BW=64: 4 * 4 = 16, total = 16384
        BLOCK_H = 32
        BLOCK_W = 64

        num_h_tiles = triton.cdiv(H_out, BLOCK_H)
        num_w_tiles = triton.cdiv(W_out, BLOCK_W)

        # grid: (N*C_out, num_h_tiles, num_w_tiles) - 3D
        grid = (N * C_out, num_h_tiles, num_w_tiles)

        _conv2d_clamp_kernel[grid](
            x, weight, bias_t, out,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            KH, KW,
            sh, sw,
            ph, pw,
            dh, dw,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
