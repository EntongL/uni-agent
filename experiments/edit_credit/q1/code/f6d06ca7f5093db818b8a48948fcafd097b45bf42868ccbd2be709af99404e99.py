import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    in_ch, out_ch, width, ksize, out_width,
    stride_xb, stride_xc,
    BLOCK_OW: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % out_ch
    b = pid // out_ch
    offs_ow = tl.arange(0, BLOCK_OW)
    omask = offs_ow < out_width
    acc = tl.zeros((BLOCK_OW,), dtype=tl.float32)
    for k in range(ksize):
        pos = offs_ow + k
        pmask = omask & (pos < width)
        for ic in range(in_ch):
            xv = tl.load(x_ptr + b * stride_xb + ic * stride_xc + pos,
                         mask=pmask, other=0.0)
            wv = tl.load(w_ptr + o * ksize + k * in_ch + ic)
            acc += xv * wv
    bias = tl.load(bias_ptr + o * 1)
    acc += bias
    tl.store(out_ptr + b * out_ch * out_width + o * out_width + offs_ow,
             acc.to(out_ptr.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.l1_loss = nn.L1Loss()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        x = x.contiguous()
        batch, in_ch, width = x.shape
        out_ch = self.out_channels
        out_width = width - self.kernel_size + 1
        out = torch.empty((batch, out_ch, out_width), device=x.device, dtype=x.dtype)
        w = self.conv.weight
        b = self.conv.bias
        bias = self.bias
        grid = (batch * out_ch,)
        _conv1d_kernel[grid](
            x, w, b, bias, out,
            in_ch, out_ch, width, self.kernel_size, out_width,
            x.stride(0), x.stride(1),
            BLOCK_OW=triton.next_power_of_2(out_width),
            num_warps=4,
        )
        return out
