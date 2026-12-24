import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kH, kW, dilation, padding, stride,
    H_out, W_out,
):
    # 2D grid: (N, H_out). Each program loops over W_out.
    n = tl.program_id(0)
    h_out = tl.program_id(1)

    for w_out in range(W_out):
        l = h_out * W_out + w_out
        for c in range(C):
            for kh in range(kH):
                for kw in range(kW):
                    h_in = h_out * stride - padding + kh * dilation
                    w_in = w_out * stride - padding + kw * dilation
                    inb = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)
                    val = tl.load(x_ptr + ((n * C + c) * H + h_in) * W + w_in,
                                  mask=inb, other=0.0)
                    val = tl.where(inb & (h_in >= w_in), val, 0.0)
                    out_idx = ((n * (C * kH * kW) + (c * kH + kh) * kW + kw) * W_out * H_out) + l
                    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, kernel_size, dilation, padding, stride):
        super().__init__()
        self.input_size = input_size
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        N, C, H, W = x.shape
        kH = kW = self.kernel_size
        dilation = self.dilation
        padding = self.padding
        stride = self.stride
        H_out = (H + 2 * padding - dilation * (kH - 1) - 1) // stride + 1
        W_out = (W + 2 * padding - dilation * (kW - 1) - 1) // stride + 1
        out = torch.empty((N, C * kH * kW, H_out * W_out), device=x.device, dtype=x.dtype)
        grid = (N, H_out)
        _tril_unfold_kernel[grid](x, out, N, C, H, W, kH, kW, dilation, padding, stride, H_out, W_out)
        return out
