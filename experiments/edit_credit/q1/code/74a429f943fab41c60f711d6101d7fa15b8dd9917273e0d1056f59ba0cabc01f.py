import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    X, W, B, Out,
    N, C, H, Wd,
    OH, OW,
    R, S,
    stride, padding, dilation,
    num_out_ch,
    total,
    BM: tl.constexpr,
):
    start = tl.program_id(0)
    step = tl.num_programs(0)

    for pid in range(start, total, step):
        # pid encodes (n, oh, ow)
        ow = pid % OW
        tmp = pid // OW
        oh = tmp % OH
        n = tmp // OH

        # input base pointer: [N, C, H, Wd]
        xbase = X + n * (C * H * Wd)

        # output row offset for this (n, oh, ow)
        out_row_off = n * (num_out_ch * OH * OW) + oh * OW + ow

        # iterate over output channels
        for oc in range(num_out_ch):
            acc = tl.zeros((BM,), dtype=tl.float32)
            for c in range(C):
                for r in range(R):
                    for s in range(S):
                        in_h = oh * stride - padding + r * dilation
                        in_w = ow * stride - padding + s * dilation
                        # load input tile along width
                        cols = s + tl.arange(0, BM)
                        valid = (in_h >= 0) & (in_h < H) & (cols >= 0) & (cols < Wd)
                        xptr = xbase + c * (H * Wd) + in_h * Wd + cols
                        xval = tl.load(xptr, mask=valid, other=0.0)
                        wptr = W + oc * (C * R * S) + c * (R * S) + r * S + s
                        wval = tl.load(wptr)
                        acc += xval * wval
            # add bias
            bval = tl.load(B + oc)
            acc += bval
            # output positions: oc * (OH*OW) + row, row = oh*OW + [0..OW)
            optr = Out + out_row_off + oc * (OH * OW) + tl.arange(0, BM)
            tl.store(optr, acc.to(Out.dtype.element_ty))


@triton.jit
def _pad_leaky_kernel(
    In, Bias, Out,
    K, OH, OW,
    negative_slope,
    total,
    BM: tl.constexpr,
):
    start = tl.program_id(0)
    step = tl.num_programs(0)

    for pid in range(start, total, step):
        # pid encodes a linear index over [N, K, OH, OW]
        ow = pid % OW
        tmp = pid // OW
        oh = tmp % OH
        tmp = tmp // OH
        k = tmp % K
        n = tmp // K

        # load input tile along width (row = oh*OW + [0..OW))
        cols = tl.arange(0, BM)
        valid = cols < OW
        iptr = In + n * (K * OH * OW) + k * (OH * OW) + oh * OW + cols
        xval = tl.load(iptr, mask=valid, other=0.0).to(tl.float32)

        # leaky relu
        yval = tl.where(xval >= 0.0, xval, negative_slope * xval)

        # output row: pad1d(0,1) -> OW+1, last column is 0
        optr = Out + n * (K * OH * (OW + 1)) + k * (OH * (OW + 1)) + oh * (OW + 1) + cols

        # add bias to the valid (non-padded) columns
        bval = tl.load(Bias + k)
        tl.store(optr, (yval + bval).to(Out.dtype.element_ty), mask=valid)

        # padded (last) column stays 0; no bias added
        pad_ptr = optr + OW
        tl.store(pad_ptr, tl.zeros((1,), dtype=Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            kernel_size = tuple(int(v) for v in kernel_size)
        if isinstance(padding, (tuple, list)):
            padding = tuple(int(v) for v in padding)
        if isinstance(bias_shape, (tuple, list)):
            bias_shape = tuple(int(v) for v in bias_shape)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.bias_shape = bias_shape
        self.negative_slope = negative_slope
        self.stride = 1
        self.dilation = 1
        self.conv_weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1])
        )
        self.conv_bias = nn.Parameter(torch.zeros(out_channels))
        self.bias = nn.Parameter(torch.rand(*bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        R, S = self.kernel_size
        stride = self.stride
        padding = self.padding[0]
        dilation = self.dilation
        K = self.out_channels

        OH = (H + 2 * padding - dilation * (R - 1) - 1) // stride + 1
        OW = (Wd + 2 * padding - dilation * (S - 1) - 1) // stride + 1

        conv_out = torch.empty((N, K, OH, OW), device=x.device, dtype=x.dtype)

        total = N * OH * OW
        grid = (256,)
        _conv2d_kernel[grid](
            x, self.conv_weight, self.conv_bias, conv_out,
            N, C, H, Wd,
            OH, OW,
            R, S,
            stride, padding, dilation,
            K,
            total,
            BM=32,
            num_warps=4,
        )

        out = torch.zeros((N, K, OH, OW + 1), device=x.device, dtype=x.dtype)

        total2 = N * K * OH * OW
        _pad_leaky_kernel[grid](
            conv_out, self.bias, out,
            K, OH, OW,
            self.negative_slope,
            total2,
            BM=32,
            num_warps=4,
        )
        return out
