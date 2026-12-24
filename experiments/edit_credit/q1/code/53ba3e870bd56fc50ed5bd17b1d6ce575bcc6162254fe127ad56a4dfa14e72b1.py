import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, Cin, Cout, Hin, Win, Hout, Wout,
    K, stride, pad,
    OUT_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OUT_PER_PROG
    c = pid % OUT_PER_PROG

    hi = tl.arange(0, OUT_PER_PROG)
    wi = tl.arange(0, OUT_PER_PROG)
    hh, ww = tl.meshgrid(hi, wi, is_contiguous=False)
    hidx = b * Hout * Wout + hh * Wout + ww

    valid = (hh < Hout) & (ww < Wout)

    acc = tl.zeros([OUT_PER_PROG, OUT_PER_PROG], dtype=tl.float32)

    for ki in tl.static_range(K):
        for kj in tl.static_range(K):
            h_in = (hh + ki) // stride - pad
            w_in = (ww + kj) // stride - pad
            inside = valid & (h_in >= 0) & (h_in < Hin) & (w_in >= 0) & (w_in < Win)

            for cin in tl.static_range(Cin):
                woff = ((c * K + ki) * K + kj) * Cin + cin
                w = tl.load(w_ptr + woff)
                xoff = b * Cin * Hin * Win + cin * Hin * Win + h_in * Win + w_in
                xv = tl.load(x_ptr + xoff, mask=inside, other=0.0)
                acc += xv * w

    bias = tl.load(bias_ptr + c)
    acc = acc + bias

    outoff = b * Cout * Hout * Wout + c * Hout * Wout + hidx
    tl.store(out_ptr + outoff, acc.to(out_ptr.dtype.element_ty), mask=valid)


@triton.jit
def _bilinear_up2_kernel(
    in_ptr, out_ptr,
    Cout, Hin, Win, Hout, Wout,
    OUT_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OUT_PER_PROG
    c = pid % OUT_PER_PROG

    hi = tl.arange(0, OUT_PER_PROG)
    wi = tl.arange(0, OUT_PER_PROG)
    hh, ww = tl.meshgrid(hi, wi, is_contiguous=False)
    valid = (hh < Hout) & (ww < Wout)

    # scale factor 2, align_corners=False
    src_y = (hh + 0.5) * 0.5 - 0.5
    src_x = (ww + 0.5) * 0.5 - 0.5

    y0 = tl.floor(src_y).to(tl.int32)
    x0 = tl.floor(src_x).to(tl.int32)
    fy = src_y - y0.to(tl.float32)
    fx = src_x - x0.to(tl.float32)

    y0c = tl.minimum(tl.maximum(y0, 0), Hin - 1)
    x0c = tl.minimum(tl.maximum(x0, 0), Win - 1)
    y1c = tl.minimum(tl.maximum(y0 + 1, 0), Hin - 1)
    x1c = tl.minimum(tl.maximum(x0 + 1, 0), Win - 1)

    base = b * Cout * Hin * Win + c * Hin * Win

    v00 = tl.load(in_ptr + base + y0c * Win + x0c, mask=valid, other=0.0)
    v01 = tl.load(in_ptr + base + y0c * Win + x1c, mask=valid, other=0.0)
    v10 = tl.load(in_ptr + base + y1c * Win + x0c, mask=valid, other=0.0)
    v11 = tl.load(in_ptr + base + y1c * Win + x1c, mask=valid, other=0.0)

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bot * fy

    outoff = b * Cout * Hout * Wout + c * Hout * Wout + hh * Wout + ww
    tl.store(out_ptr + outoff, val.to(out_ptr.dtype.element_ty), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scale_factor, mode):
        super().__init__()
        self.transpose_conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        if not x.is_cuda:
            x = self.transpose_conv(x)
            x = self.upsample(x)
            return x

        weight = self.transpose_conv.weight
        bias = self.transpose_conv.bias
        dev = x.device
        dtype = x.dtype

        B, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        stride = self.stride
        pad = self.padding

        Hout = (Hin - 1) * stride - 2 * pad + K + self.output_padding
        Wout = (Win - 1) * stride - 2 * pad + K + self.output_padding

        conv = torch.empty(B, Cout, Hout, Wout, device=dev, dtype=dtype)

        OUT_PER_PROG = 32
        grid_conv = (B * Cout,)
        _conv_transpose_kernel[grid_conv](
            x, weight, bias, conv,
            B, Cin, Cout, Hin, Win, Hout, Wout,
            K, stride, pad,
            OUT_PER_PROG=OUT_PER_PROG,
            num_warps=8,
        )

        scale = self.scale_factor
        Uout = int(round(Hout * scale))
        Vout = int(round(Wout * scale))
        up = torch.empty(B, Cout, Uout, Vout, device=dev, dtype=dtype)

        _bilinear_up2_kernel[grid_conv](
            conv, up,
            Cout, Hout, Wout, Uout, Vout,
            OUT_PER_PROG=OUT_PER_PROG,
            num_warps=8,
        )
        return up
