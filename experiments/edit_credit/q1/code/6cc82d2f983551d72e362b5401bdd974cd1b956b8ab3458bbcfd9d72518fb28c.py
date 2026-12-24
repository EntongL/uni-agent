import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, Hin, Win, Hout, Wout,
    Cout,
    K: tl.constexpr, stride: tl.constexpr, pad: tl.constexpr,
    Cin: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (batch, output_h, output_w) spatial location.
    # Each program computes the [Cout] output channels for that location by
    # accumulating over all input channels and all kernel taps.
    pid = tl.program_id(0)
    W = Wout
    oh = pid // W
    ow = pid % W
    b = pid // (Hout * Wout)

    co = tl.arange(0, BLOCK)
    comask = co < Cout

    acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for ki in tl.static_range(K):
        for kj in tl.static_range(K):
            ih = (oh - ki) // stride + pad
            iw = (ow - kj) // stride + pad
            inmask = (ih >= 0) & (ih < Hin) & (iw >= 0) & (iw < Win)
            for cin in tl.static_range(Cin):
                woff = (co * Cin + cin) * K * K + ki * K + kj
                w = tl.load(w_ptr + woff, mask=comask, other=0.0).to(tl.float32)
                xoff = b * Cin * Hin * Win + cin * Hin * Win + ih * Win + iw
                xv = tl.load(x_ptr + xoff, mask=inmask, other=0.0).to(tl.float32)
                xv = tl.where(comask, xv, 0.0)
                acc += xv * w

    bias = tl.load(bias_ptr + co, mask=comask, other=0.0).to(tl.float32)
    acc = acc + bias

    outoff = (b * Cout + co) * Hout * Wout + oh * Wout + ow
    tl.store(out_ptr + outoff, acc.to(out_ptr.dtype.element_ty), mask=comask)


@triton.jit
def _bilinear_upsample_kernel(
    in_ptr, out_ptr,
    B, Hin, Win, Hout, Wout,
    scale,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (batch, out_h, out_w) output location; computes [C] channels.
    pid = tl.program_id(0)
    ow = pid % Wout
    oh = pid // Wout
    b = pid // (Hout * Wout)

    c = tl.arange(0, BLOCK)
    cmask = c < C

    # align_corners=False (PyTorch default): src = (dst + 0.5) / scale - 0.5
    sx = (ow + 0.5) / scale - 0.5
    sy = (oh + 0.5) / scale - 0.5
    x0 = tl.floor(sx).to(tl.int32)
    y0 = tl.floor(sy).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    fx = sx - x0.to(tl.float32)
    fy = sy - y0.to(tl.float32)

    x0c = tl.minimum(tl.maximum(x0, 0), Win - 1)
    x1c = tl.minimum(tl.maximum(x1, 0), Win - 1)
    y0c = tl.minimum(tl.maximum(y0, 0), Hin - 1)
    y1c = tl.minimum(tl.maximum(y1, 0), Hin - 1)

    base = b * C * Hin * Win + c * Hin * Win
    v00 = tl.load(in_ptr + base + y0c * Win + x0c, mask=cmask, other=0.0)
    v01 = tl.load(in_ptr + base + y0c * Win + x1c, mask=cmask, other=0.0)
    v10 = tl.load(in_ptr + base + y1c * Win + x0c, mask=cmask, other=0.0)
    v11 = tl.load(in_ptr + base + y1c * Win + x1c, mask=cmask, other=0.0)

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bot * fy

    outoff = (b * C + c) * Hout * Wout + oh * Wout + ow
    tl.store(out_ptr + outoff, val.to(out_ptr.dtype.element_ty), mask=cmask)


def _to_int(v):
    if isinstance(v, (tuple, list)):
        return int(v[0])
    return int(v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, scale_factor, mode):
        super(ModelNew, self).__init__()
        self.transpose_conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode=mode)
        self.in_channels = _to_int(in_channels)
        self.out_channels = _to_int(out_channels)
        self.kernel_size = _to_int(kernel_size)
        self.stride = _to_int(stride)
        self.padding = _to_int(padding)
        self.output_padding = _to_int(output_padding)
        self.scale_factor = float(scale_factor)
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        stride = self.stride
        pad = self.padding
        op = self.output_padding

        Hout = (Hin - 1) * stride - 2 * pad + K + op
        Wout = (Win - 1) * stride - 2 * pad + K + op

        dev = x.device
        dtype = x.dtype

        conv = torch.empty((B, Cout, Hout, Wout), device=dev, dtype=dtype)
        block = triton.next_power_of_2(Cout)
        grid = (B * Hout * Wout,)
        _conv_transpose_kernel[grid](
            x, self.transpose_conv.weight, self.transpose_conv.bias, conv,
            B, Hin, Win, Hout, Wout, Cout,
            K=K, stride=stride, pad=pad, Cin=Cin,
            BLOCK=block,
        )

        scale = self.scale_factor
        Uout = int(round(Hout * scale))
        Vout = int(round(Wout * scale))
        up = torch.empty((B, Cout, Uout, Vout), device=dev, dtype=dtype)
        ublock = triton.next_power_of_2(Cout)
        ugrid = (B * Uout * Vout,)
        _bilinear_upsample_kernel[ugrid](
            conv, up,
            B, Hout, Wout, Uout, Vout, scale,
            C=Cout, BLOCK=ublock,
        )
        return up
