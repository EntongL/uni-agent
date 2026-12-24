import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr,          # (B, C, H, W)
    w_ptr,          # (O, C, kH, kW)
    b_ptr,          # (O,)
    out_ptr,        # (B, O, Hout, Wout)
    B, C, H, W,
    Hout, Wout,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    kH, kW,
    BLOCK: tl.constexpr,
):
    # One program per output-channel; loops over batch x spatial output.
    # out = softplus(conv2d(x, weight, bias)) via direct im2col accumulation.
    oc = tl.program_id(0)
    O = tl.num_programs(0)

    total = B * Hout * Wout
    nprog = O

    for start in range(0, total, nprog):
        pos = start + oc + tl.arange(0, BLOCK)
        m = pos < total
        b = pos // (Hout * Wout)
        hw = pos % (Hout * Wout)
        oh = hw // Wout
        ow = hw % Wout

        cidx = tl.arange(0, BLOCK)
        cm = cidx < C
        acc = tl.load(b_ptr + oc) + tl.zeros((BLOCK,), dtype=tl.float32)

        for c in range(C):
            wbase = (oc * C + c) * kH * kW
            xbase = (b * C + c) * H * W
            for kh in range(kH):
                for kw in range(kW):
                    wval = tl.load(w_ptr + wbase + kh * kW + kw).to(tl.float32)
                    ih = oh * stride_h + kh * dil_h - pad_h
                    iw = ow * stride_w + kw * dil_w - pad_w
                    valid = m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                    xoff = xbase + ih * W + iw
                    xval = tl.load(x_ptr + xoff, mask=valid, other=0.0).to(tl.float32)
                    acc += xval * wval

        # numerically-stable softplus: x + log1p(exp(-x))
        sp = acc + tl.log1p(tl.exp(-acc))

        outoff = ((b * O + oc) * Hout + oh) * Wout + ow
        tl.store(out_ptr + outoff, sp.to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super(ModelNew, self).__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if isinstance(kernel_size, (tuple, list)):
            self.kH, self.kW = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kH = self.kW = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.stride_h, self.stride_w = int(stride[0]), int(stride[1])
        else:
            self.stride_h = self.stride_w = int(stride)
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dil_h, self.dil_w = int(dilation[0]), int(dilation[1])
        else:
            self.dil_h = self.dil_w = int(dilation)

        self.weight = nn.Parameter(
            torch.empty(self.out_channels, self.in_channels, self.kH, self.kW)
        )
        self.bias = nn.Parameter(torch.zeros(self.out_channels))
        # Initialize like nn.Conv2d (kaiming_uniform, fan_in = C*kH*kW).
        fan_in = self.in_channels * self.kH * self.kW
        std = 1.0 / (fan_in ** 0.5)
        bound = (3.0 * std) ** 0.5
        torch.nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        O = self.out_channels
        Hout = (H + 2 * self.pad_h - self.dil_h * (self.kH - 1) - 1) // self.stride_h + 1
        Wout = (W + 2 * self.pad_w - self.dil_w * (self.kW - 1) - 1) // self.stride_w + 1
        out = torch.empty((B, O, Hout, Wout), dtype=x.dtype, device=x.device)
        if out.numel() == 0:
            return out

        BLOCK = 64
        grid = (O,)
        _conv2d_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            B, C, H, W,
            Hout, Wout,
            self.stride_h, self.stride_w,
            self.pad_h, self.pad_w,
            self.dil_h, self.dil_w,
            self.kH, self.kW,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
