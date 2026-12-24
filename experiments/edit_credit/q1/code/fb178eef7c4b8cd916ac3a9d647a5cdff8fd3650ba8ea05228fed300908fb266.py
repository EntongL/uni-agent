import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    N, C_in, C_out, H_in, W_in, H_out, W_out,
    kH, kW, stride, padding, output_padding,
):
    h_out = tl.program_id(0)
    w_out = tl.program_id(1)
    n = tl.program_id(2)

    for c_out in range(C_out):
        acc = 0.0
        for kh in range(kH):
            for kw in range(kW):
                h_in = (h_out - padding - output_padding) * stride - kh + stride - 1
                w_in = (w_out - padding - output_padding) * stride - kw + stride - 1
                if (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in):
                    for c_in in range(C_in):
                        wv = tl.load(weight_ptr + (c_in * C_out + c_out) * kH * kW + kh * kW + kw)
                        iv = tl.load(input_ptr + (n * C_in + c_in) * H_in * W_in + h_in * W_in + w_in)
                        acc += iv * wv
        out_idx = (n * C_out + c_out) * H_out * W_out + h_out * W_out + w_out
        tl.store(output_ptr + out_idx, acc)


@triton.jit
def _conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    N, C_in, C_out, H, W,
    kH, kW, padding,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    ACTIVATE: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    n = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    for hi in range(BLOCK_H):
        h_out = h0 + hi
        for wi in range(BLOCK_W):
            w_out = w0 + wi
            for c_out in range(C_out):
                acc = 0.0
                for kh in range(kH):
                    for kw in range(kW):
                        h_in = h_out + kh - padding
                        w_in = w_out + kw - padding
                        if (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W):
                            for c_in in range(C_in):
                                wv = tl.load(weight_ptr + (c_out * C_in + c_in) * kH * kW + kh * kW + kw)
                                iv = tl.load(input_ptr + (n * C_in + c_in) * H * W + h_in * W + w_in)
                                acc += iv * wv
                if ACTIVATE:
                    acc = tl.maximum(acc, 0.0)
                out_idx = (n * C_out + c_out) * H * W + h_out * W + w_out
                tl.store(output_ptr + out_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        x = x.contiguous().float()
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        ks = self.kernel_size
        H_out = (H_in - 1) * self.stride - 2 * self.padding + self.output_padding + ks
        W_out = (W_in - 1) * self.stride - 2 * self.padding + self.output_padding + ks

        ct_out = torch.empty(N, C_out, H_out, W_out, device=x.device, dtype=torch.float32)
        wt = self.conv_transpose.weight.float().contiguous()
        grid_ct = (H_out, W_out, N)
        _conv_transpose2d_kernel[grid_ct](
            x, wt, ct_out, N, C_in, C_out, H_in, W_in, H_out, W_out,
            ks, ks, self.stride, self.padding, self.output_padding,
        )

        conv1 = self.module_dict["conv1"]
        c1_out = conv1.out_channels
        h1 = torch.empty(N, c1_out, H_out, W_out, device=x.device, dtype=torch.float32)
        w1 = conv1.weight.float().contiguous()
        grid1 = (H_out // 4, W_out // 4, N)
        _conv2d_kernel[grid1](
            ct_out, w1, h1, N, C_out, c1_out, H_out, W_out, 3, 3, 1,
            BLOCK_H=4, BLOCK_W=4, ACTIVATE=True,
        )
        if conv1.bias is not None:
            h1 += conv1.bias.float()[None, :, None, None]

        conv2 = self.module_dict["conv2"]
        c2_out = conv2.out_channels
        result = torch.empty(N, c2_out, H_out, W_out, device=x.device, dtype=torch.float32)
        w2 = conv2.weight.float().contiguous()
        grid2 = (H_out // 4, W_out // 4, N)
        _conv2d_kernel[grid2](
            h1, w2, result, N, c1_out, c2_out, H_out, W_out, 3, 3, 1,
            BLOCK_H=4, BLOCK_W=4, ACTIVATE=False,
        )
        if conv2.bias is not None:
            result += conv2.bias.float()[None, :, None, None]

        return result.to(x.dtype)
