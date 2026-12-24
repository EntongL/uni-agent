import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, width, ksize,
    stride_xb, stride_xc,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % out_ch
    b = pid // out_ch
    offs_w = tl.arange(0, BLOCK_W)
    wmask = offs_w < width
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(ksize):
        pos = offs_w + k - (ksize - 1)
        pmask = wmask & (pos >= 0) & (pos < width)
        for ic in range(in_ch):
            xv = tl.load(x_ptr + b * stride_xb + ic * stride_xc + pos,
                         mask=pmask, other=0.0)
            wv = tl.load(w_ptr + o * ksize + k * in_ch + ic)
            acc += xv * wv
    bias = tl.load(bias_ptr + o * 1)
    acc += bias
    tl.store(out_ptr + b * out_ch * width + o * width + offs_w,
             acc.to(out_ptr.dtype.element_ty), mask=wmask)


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
        out = torch.empty((batch, out_ch, width), device=x.device, dtype=x.dtype)
        w = self.conv.weight
        b = self.conv.bias
        bias = self.bias
        grid = (batch * out_ch,)
        _conv1d_kernel[grid](
            x, w, b, bias, out,
            batch, in_ch, out_ch, width, self.kernel_size,
            x.stride(0), x.stride(1),
            BLOCK_W=triton.next_power_of_2(width),
            num_warps=4,
        )
        return out
