import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    X, W, B, Out,
    N, C, H, Wd,
    OH, OW,
    K, R, S,
    stride, padding, dilation,
    num_out_ch,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (n, oh, ow)
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    n = tmp // OH

    # output row index in the flattened H*W output
    row = oh * OW + ow

    # weight: [num_out_ch, C, R, S]
    wbase = W + (n * 0)  # weight shared across batch
    # input: [N, C, H, Wd]
    xbase = X + n * (C * H * Wd)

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
                    wptr = wbase + oc * (C * R * S) + c * (R * S) + r * S + s
                    wval = tl.load(wptr)
                    acc += xval * wval
        # add bias
        bptr = B + oc
        bval = tl.load(bptr)
        acc += bval
        # softplus: log(1 + exp(x))
        out = tl.log1p(tl.exp(acc))
        optr = Out + n * (num_out_ch * OH * OW) + oc * (OH * OW) + row
        tl.store(optr, out.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.05
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        N, C, H, Wd = x.shape
        K = self.kernel_size
        R = S = K
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        num_out_ch = self.out_channels

        OH = (H + 2 * padding - dilation * (R - 1) - 1) // stride + 1
        OW = (Wd + 2 * padding - dilation * (S - 1) - 1) // stride + 1

        out = torch.empty((N, num_out_ch, OH, OW), device=x.device, dtype=x.dtype)

        grid = (N * OH * OW,)
        _conv2d_softplus_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, H, Wd,
            OH, OW,
            K, R, S,
            stride, padding, dilation,
            num_out_ch,
            BM=32,
            num_warps=4,
        )
        return out
