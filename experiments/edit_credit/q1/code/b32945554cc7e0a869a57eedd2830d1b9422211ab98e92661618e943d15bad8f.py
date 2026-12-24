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
    # Each program handles one (batch, output-channel) pair and loops over the
    # spatial output positions.  The reference computes
    #   out = softplus(conv2d(x, weight, bias))
    # using a direct (im2col) accumulation over the kernel window.
    pid = tl.program_id(0)
    Bp = B
    b = pid // Bp
    oc = pid % Bp

    hw = Hout * Wout
    hw_total = hw
    nprog = tl.num_programs(0)

    for start in range(0, hw_total, nprog):
        # spatial index within this (b, oc) tile
        p = start + tl.program_id(0) % nprog
        pos = p + tl.arange(0, BLOCK)
        m = pos < hw
        oh = pos // Wout
        ow = pos % Wout

        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        # bias
        bias = tl.load(b_ptr + oc)

        for kh in tl.static_range(kH):
            for kw in tl.static_range(kW):
                ih = oh * stride_h + kh * dil_h - pad_h
                iw = ow * stride_w + kw * dil_w - pad_w
                valid = m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                # weight (O, C, kH, kW)
                w_base = (oc * C) * kH * kW + kh * kW + kw
                for c in tl.static_range(C):
                    xoff = ((b * C + c) * H + ih) * W + iw
                    xval = tl.load(x_ptr + xoff, mask=valid, other=0.0).to(tl.float32)
                    wval = tl.load(w_ptr + w_base + c * kH * kW).to(tl.float32)
                    acc += xval * wval

        acc += bias
        # softplus: log(1 + exp(x))
        sp = tl.log(1.0 + tl.exp(acc))

        # out (B, O, Hout, Wout)
        outoff = ((b * Bp + oc) * Hout + oh) * Wout + ow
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
        grid = (B * O,)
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
