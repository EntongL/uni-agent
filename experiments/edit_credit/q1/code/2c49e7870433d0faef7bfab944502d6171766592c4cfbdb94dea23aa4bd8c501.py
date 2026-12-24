import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, tl.math.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, height, width,
    pad_h, pad_w,
    KH: tl.constexpr, KW: tl.constexpr, IC: tl.constexpr,
):
    total = out_channels * batch_size * height * width
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for base in range(pid, total, num_progs):
        oc = base // (batch_size * height * width)
        rem = base % (batch_size * height * width)
        b = rem // (height * width)
        rem2 = rem % (height * width)
        h = rem2 // width
        w = rem2 % width

        # Load weight for this output channel: shape (IC, KH, KW) = (IC*KH*KW,)
        # weight layout: [oc, ic, kh, kw] contiguous
        w_offs = tl.arange(0, IC * KH * KW)
        weights = tl.load(weight_ptr + oc * (IC * KH * KW) + w_offs)

        acc = tl.zeros((IC * KH * KW,), dtype=tl.float32)
        for kh in tl.range(0, KH):
            for kw in tl.range(0, KW):
                ih = h + kh - pad_h
                iw = w + kw - pad_w
                if (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width):
                    # Load input patch for all channels at (ih, iw)
                    ic_offs = tl.arange(0, IC)
                    x_vals = tl.load(x_ptr + (b * IC + ic_offs) * height * width + ih * width + iw)
                    # weights for this (kh, kw): indices ic*KH*KW + kh*KW + kw for ic in [0,IC)
                    w_slice = tl.load(weight_ptr + oc * (IC * KH * KW) + ic_offs * (KH * KW) + kh * KW + kw)
                    acc += x_vals * w_slice

        result = tl.sum(acc) + tl.load(bias_ptr + oc)
        out_off = ((b * out_channels + oc) * height + h) * width + w
        tl.store(out_ptr + out_off, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        out_channels = self.conv2d.out_channels
        pad_h, pad_w = self.conv2d.padding
        kh, kw = self.conv2d.kernel_size

        # Step 1: compute log(x) in Triton
        log_x = torch.empty_like(x)
        n_elements = x.numel()
        grid_log = (256,)
        _log_kernel[grid_log](x, log_x, n_elements, BLOCK=4096)

        # Step 2: conv2d in Triton
        out = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)
        grid_conv = (256,)
        _conv2d_kernel[grid_conv](
            log_x, self.conv2d.weight, self.conv2d.bias, out,
            batch_size, in_channels, out_channels, height, width,
            pad_h, pad_w,
            KH=kh, KW=kw, IC=in_channels,
        )
        return out
