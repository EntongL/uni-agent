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
    total = batch_size * out_channels * height * width
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for base in range(pid, total, num_progs):
        b = base // (out_channels * height * width)
        rem = base % (out_channels * height * width)
        oc = rem // (height * width)
        rem2 = rem % (height * width)
        h = rem2 // width
        w = rem2 % width

        # Precompute the full weight slice for this output channel once
        # (loop-invariant): shape (IC, KH, KW) contiguous in memory.
        ic_v = tl.arange(0, IC)
        k_v = tl.arange(0, KH * KW)
        w_vec = tl.load(weight_ptr + oc * (IC * KH * KW) + ic_v * (KH * KW) + k_v)
        w_mat = tl.reshape(w_vec, (IC, KH, KW))

        acc = tl.zeros((IC, KH, KW), dtype=tl.float32)
        for kh in range(0, KH):
            for kw in range(0, KW):
                ih = h + kh - pad_h
                iw = w + kw - pad_w
                in_bounds = (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
                if in_bounds:
                    xv = tl.load(x_ptr + b * IC * height * width + ih * width + iw)
                    for ic in range(0, IC):
                        xv_ic = tl.load(x_ptr + (b * IC + ic) * height * width + ih * width + iw)
                        w_ic = tl.sum(tl.where(ic_v == ic, w_vec, 0.0))
                        acc += xv_ic * w_ic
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

        log_x = torch.empty_like(x)
        n_elements = x.numel()
        _log_kernel[(256,)](x, log_x, n_elements, BLOCK=4096)

        out = torch.empty((batch_size, out_channels, height, width), dtype=x.dtype, device=x.device)
        _conv2d_kernel[(256,)](
            log_x, self.conv2d.weight, self.conv2d.bias, out,
            batch_size, in_channels, out_channels, height, width,
            pad_h, pad_w,
            KH=kh, KW=kw, IC=in_channels,
        )
        return out
