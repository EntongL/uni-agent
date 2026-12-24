import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C_in, H_in, W_in, H_out, W_out,
    C_out, kH, kW,
    pad_h, pad_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (C_out * H_out * W_out)
    rem = pid % (C_out * H_out * W_out)
    oc = rem // (H_out * W_out)
    rem2 = rem % (H_out * W_out)
    oh = rem2 // W_out
    ow = rem2 % W_out

    # output tile of size BLOCK_H x BLOCK_W starting at (oh, ow)
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for ic in range(C_in):
        for kh in range(kH):
            for kw in range(kW):
                # input row/col
                ih = oh - pad_h + kh
                iw = ow - pad_w + kw
                # load input tile [BLOCK_H, BLOCK_W]
                rows = ih + tl.arange(0, BLOCK_H)
                cols = iw + tl.arange(0, BLOCK_W)
                row_mask = (rows >= 0) & (rows < H_in)
                col_mask = (cols >= 0) & (cols < W_in)
                mask = row_mask[:, None] & col_mask[None, :]
                # x layout: [N, C_in, H_in, W_in]
                base = x_ptr + n * C_in * H_in * W_in + ic * H_in * W_in
                x_tile = tl.load(base + rows[:, None] * W_in + cols[None, :],
                                 mask=mask, other=0.0)
                x_tile = tl.log(x_tile + 1e-6)
                # weight layout: [C_out, C_in, kH, kW]
                w_val = tl.load(weight_ptr + oc * C_in * kH * kW + ic * kH * kW + kh * kW + kw)
                acc += x_tile * w_val
    bias = tl.load(bias_ptr + oc)
    acc += bias
    # store
    rows = oh + tl.arange(0, BLOCK_H)
    cols = ow + tl.arange(0, BLOCK_W)
    out_base = out_ptr + n * C_out * H_out * W_out + oc * H_out * W_out
    tl.store(out_base + rows[:, None] * W_out + cols[None, :], acc,
             mask=(rows < H_out)[:, None] & (cols < W_out)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kH = kernel_size[0]
            self.kW = kernel_size[1]
        else:
            self.kH = kernel_size
            self.kW = kernel_size
        self.stride = stride
        if isinstance(padding, (tuple, list)):
            self.pad_h = padding[0]
            self.pad_w = padding[1]
        else:
            self.pad_h = padding
            self.pad_w = padding
        self.has_bias = bias
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, self.kH, self.kW))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        H_out = (H_in + 2 * self.pad_h - self.kH) // self.stride + 1
        W_out = (W_in + 2 * self.pad_w - self.kW) // self.stride + 1
        out = torch.empty((N, self.out_channels, H_out, W_out), dtype=torch.float32, device=x.device)
        grid = (N * self.out_channels * H_out * W_out,)
        _conv2d_kernel[grid](
            x, self.weight, self.bias, out,
            N, C_in, H_in, W_in, H_out, W_out,
            self.out_channels, self.kH, self.kW,
            self.pad_h, self.pad_w,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
