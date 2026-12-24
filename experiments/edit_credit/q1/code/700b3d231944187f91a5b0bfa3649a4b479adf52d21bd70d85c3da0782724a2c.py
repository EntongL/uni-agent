import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct2d_deconv_kernel(
    X, W, BIAS, Y,
    B, C_in, H_in, W_in, C_out, H_out, W_out,
    K, S, P, OP,
    HAS_BIAS: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr,
    COB: tl.constexpr,
):
    cb = tl.program_id(0)          # co index, 0..C_out-1
    nh = tl.program_id(1)          # (n, oh) 1D
    wo = tl.program_id(2)          # (ow, inner-co) 1D

    n = nh // H_out
    oh0 = (nh % H_out) * BH
    ow0 = (wo % W_out) * BW
    co = cb + (wo // W_out) * COB

    offs_h = tl.arange(0, BH)
    offs_w = tl.arange(0, BW)
    oh = oh0 + offs_h[:, None]
    ow = ow0 + offs_w[None, :]
    rmask = (offs_h < H_out - oh0)[:, None] & (offs_w < W_out - ow0)[None, :]

    acc = tl.zeros((BH, BW), dtype=Y.dtype.element_ty)
    for ic in tl.range(0, C_in):
        for kh in tl.range(0, K):
            for kw in tl.range(0, K):
                w_val = tl.load(W + ((co * C_in + ic) * K + kh) * K + kw)
                ih = (oh - P - kh) // S          # (BH,1)
                iw = (ow - P - kw) // S          # (1,BW)
                sm = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in) & rmask
                xv = tl.load(X + ((n * C_in + ic) * H_in + ih) * W_in + iw,
                             mask=sm, other=0.0)
                acc += xv * w_val
    if HAS_BIAS:
        acc += tl.load(BIAS + co)
    tl.store(Y + ((n * C_out + co) * H_out + oh) * W_out + ow, acc, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        x = torch.acos(x)
        B, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP
        dev = x.device
        y = torch.empty((B, C_out, H_out, W_out), device=dev, dtype=x.dtype)
        W = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        BH = 16
        BW = 16
        # 3 axes (Ascend max): axis0=co(16), axis1=(n,oh) 1D, axis2=(ow,inner-co) 1D
        COB = 4
        n_inner_co = C_out // COB
        n_oh = triton.cdiv(H_out, BH)
        n_ow = triton.cdiv(W_out, BW)
        a0 = COB
        a1 = B * n_oh
        a2 = n_ow * n_inner_co
        grid = (a0, a1, a2)
        _ct2d_deconv_kernel[grid](
            x, W, bias if bias is not None else W, y,
            B, C_in, H_in, W_in, C_out, H_out, W_out,
            K, S, P, OP,
            HAS_BIAS=bias is not None,
            BH=BH, BW=BW, COB=COB,
        )
        return y
