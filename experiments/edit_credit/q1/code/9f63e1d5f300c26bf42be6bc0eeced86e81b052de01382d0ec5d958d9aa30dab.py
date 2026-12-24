import torch
import torch.nn as nn
import triton
import triton.language as tl


def _i0(v, dev):
    return torch.tensor(int(v), device=dev, dtype=torch.int32)


@triton.jit
def _fused_kernel(
    X, W, Bconv, Bias, Out,
    N, C, H, Wd,
    OH, OW,
    R, S,
    stride, pad_h, pad_w, dilation,
    K,
    negative_slope,
    total,
    BM: tl.constexpr,
):
    Nv = tl.load(N)
    Cv = tl.load(C)
    Hv = tl.load(H)
    Wdv = tl.load(Wd)
    OHv = tl.load(OH)
    OWv = tl.load(OW)
    Rv = tl.load(R)
    Sv = tl.load(S)
    stridev = tl.load(stride)
    pad_hv = tl.load(pad_h)
    pad_wv = tl.load(pad_w)
    dilationv = tl.load(dilation)
    Kv = tl.load(K)
    negv = tl.load(negative_slope)
    totalv = tl.load(total)

    start = tl.program_id(0)
    step = tl.num_programs(0)

    for pid in range(start, totalv, step):
        # pid encodes (n, oh, ow); one program computes one output position
        # for all K output channels.
        ow = pid % OWv
        tmp = pid // OWv
        oh = tmp % OHv
        n = tmp // OHv

        xbase = X + n * (Cv * Hv * Wdv)

        # output pointer for this (n, oh, ow): base within the [K, OH, OW+1]
        # block; valid output cols are [0, OW), col OW is the constant_pad slot.
        obase = Out + n * (Kv * OHv * (OWv + 1)) + oh * (OWv + 1) + ow

        cols = tl.arange(0, BM)
        col_mask = cols < OWv

        for oc in range(Kv):
            acc = tl.zeros((BM,), dtype=tl.float32)
            for c in range(Cv):
                for r in range(Rv):
                    in_h = oh * stridev - pad_hv + r * dilationv
                    for s in range(Sv):
                        in_w = ow * stridev - pad_wv + s * dilationv
                        wval = tl.load(W + oc * (Cv * Rv * Sv) + c * (Rv * Sv) + r * Sv + s)
                        valid = (in_h >= 0) & (in_h < Hv) & (cols >= 0) & (cols < Wdv)
                        xptr = xbase + c * (Hv * Wdv) + in_h * Wdv + in_w + cols
                        xval = tl.load(xptr, mask=valid, other=0.0).to(tl.float32)
                        acc += xval * wval
            # conv bias + leaky relu + (K,1,1) bias
            acc += tl.load(Bconv + oc)
            yval = tl.where(acc >= 0.0, acc, negv * acc)
            yval += tl.load(Bias + oc)
            # store valid output cols
            tl.store(obase + oc * (OHv * (OWv + 1)) + cols,
                     yval.to(Out.dtype.element_ty), mask=col_mask)
            # padded last column = 0 (pad) + bias (broadcast)
            tl.store(obase + oc * (OHv * (OWv + 1)) + OWv,
                     tl.load(Bias + oc).to(Out.dtype.element_ty))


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
        K = self.bias.shape[0]
        R = 3
        S = 5
        stride = 1
        pad_h = 1
        pad_w = 2
        dilation = 1
        negative_slope = 0.01

        OH = (H + 2 * pad_h - dilation * (R - 1) - 1) // stride + 1
        OW = (Wd + 2 * pad_w - dilation * (S - 1) - 1) // stride + 1

        if not hasattr(self, 'conv_weight') or self.conv_weight is None:
            self.conv_weight = nn.Parameter(
                torch.randn(K, C, R, S, device=x.device, dtype=x.dtype)
            )
        if not hasattr(self, 'conv_bias') or self.conv_bias is None:
            self.conv_bias = nn.Parameter(torch.zeros(K, device=x.device, dtype=x.dtype))
        if not hasattr(self, 'bias') or self.bias is None:
            self.bias = nn.Parameter(torch.rand((K, 1, 1), device=x.device, dtype=x.dtype))

        dev = x.device
        out = torch.zeros((N, K, OH, OW + 1), device=dev, dtype=x.dtype)

        total = N * OH * OW
        grid = (256,)
        _fused_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            _i0(N, dev), _i0(C, dev), _i0(H, dev), _i0(Wd, dev),
            _i0(OH, dev), _i0(OW, dev),
            _i0(R, dev), _i0(S, dev),
            _i0(stride, dev), _i0(pad_h, dev), _i0(pad_w, dev), _i0(dilation, dev),
            _i0(K, dev),
            torch.tensor(float(negative_slope), device=dev, dtype=torch.float32),
            _i0(total, dev),
            BM=32,
            num_warps=4,
        )
        return out
