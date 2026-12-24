import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
                        in_ch: tl.constexpr, out_ch: tl.constexpr,
                        ks: tl.constexpr, width: tl.constexpr,
                        out_w: tl.constexpr, BL: tl.constexpr):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    l = tl.arange(0, BL)
    l_mask = l < out_w

    # Direct conv1d: out[b, oc, l] = sum_{ic,k} x[b,ic,l+k] * w[oc,ic,k] + cb[oc]
    # then max with bias[oc]
    acc = tl.zeros((BL,), dtype=tl.float32)
    for ic in tl.range(0, in_ch):
        for k in tl.range(0, ks):
            x_val = tl.load(x_ptr + (b * in_ch + ic) * width + l + k,
                            mask=(l + k < width) & l_mask, other=0.0)
            w_val = tl.load(w_ptr + (oc * in_ch + ic) * ks + k)
            acc = tl.fma(x_val, w_val, acc)

    cb_val = tl.load(cb_ptr + oc)
    acc += cb_val

    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(acc, b_val)

    tl.store(out_ptr + (b * out_ch + oc) * out_w + l, result, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256
        self.out_width = 256 - kernel_size + 1

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, self.out_width),
                          device=x.device, dtype=x.dtype)
        BL = 256
        grid = (x.shape[0], self.out_channels)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            in_ch=self.in_channels, out_ch=self.out_channels,
            ks=self.kernel_size, width=self.width,
            out_w=self.out_width, BL=BL,
        )
        return out
