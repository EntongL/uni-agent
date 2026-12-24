import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    X, W, B, Y,
    C_in: tl.constexpr, C_out: tl.constexpr,
    H_in, W_in, H_out, W_out,
    KH: tl.constexpr, KW: tl.constexpr,
    stride, pad,
    has_bias: tl.constexpr,
    NUM_SP_TILES: tl.constexpr,
    SP_BLOCK: tl.constexpr,
    CI_BLOCK: tl.constexpr,
):
    bco = tl.program_id(0)
    b = bco // C_out
    co = bco % C_out

    ci = tl.arange(0, CI_BLOCK)
    kkh = tl.arange(0, KH)
    kkw = tl.arange(0, KW)
    sb = tl.arange(0, SP_BLOCK)

    bias = tl.load(B + co) if has_bias else 0.0

    for t in tl.range(0, NUM_SP_TILES):
        sidx = t * SP_BLOCK + sb
        ho = sidx // W_out
        wo = sidx % W_out

        h_in = ho[:, None, None, None] * stride - pad + kkh[None, None, :, None]   # [SP,1,KH,1]
        w_in = wo[:, None, None, None] * stride - pad + kkw[None, None, None, :]   # [SP,1,1,KW]

        valid = ((h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in))  # [SP,1,KH,KW]
        h_in_cl = tl.where(valid, h_in, 0)
        w_in_cl = tl.where(valid, w_in, 0)

        acc = tl.zeros((SP_BLOCK, KH, KW), dtype=X.dtype.element_ty)
        for c0 in tl.range(0, C_in, CI_BLOCK):
            cidx = c0 + ci
            x_ptrs = (X + (b * C_in + cidx[None, :, None, None]) * H_in * W_in
                      + h_in_cl * W_in
                      + w_in_cl)
            x = tl.load(x_ptrs)  # [SP, CI_BLOCK, KH, KW]
            x = tl.where(valid, x, 0.0)

            w_ptrs = W + (co * C_in * KH * KW
                          + cidx[None, :, None, None] * KH * KW
                          + kkh[None, None, :, None] * KW
                          + kkw[None, None, None, :])
            w = tl.load(w_ptrs)  # [1, CI_BLOCK, KH, KW]

            acc += tl.sum(x * w, 1)  # [SP, KH, KW]

        res = tl.sum(acc, 1)   # [SP, KW]
        res = tl.sum(res, 1)   # [SP]
        out = -(res + bias)
        y_ptrs = Y + (b * C_out + co) * H_out * W_out + sidx
        tl.store(y_ptrs, out)


def _launch_convT(x, weight, bias, has_bias, C_in, C_out, KH, KW, stride, pad, H_in, W_in):
    Bn = x.shape[0]
    H_out = (H_in - 1) * stride - 2 * pad + KH
    W_out = (W_in - 1) * stride - 2 * pad + KW
    out = torch.empty((Bn, C_out, H_out, W_out), device=x.device, dtype=x.dtype)

    NUM_BCO = Bn * C_out
    NUM_SP = H_out * W_out
    SP_BLOCK = 16
    CI_BLOCK = 16
    NUM_SP_TILES = (NUM_SP + SP_BLOCK - 1) // SP_BLOCK

    grid = (NUM_BCO,)
    _convT_kernel[grid](
        x, weight, bias, out,
        C_in, C_out,
        H_in, W_in, H_out, W_out,
        KH, KW,
        stride, pad,
        has_bias,
        NUM_SP_TILES,
        SP_BLOCK,
        CI_BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        conv = self.conv_transpose
        weight = conv.weight
        bias = conv.bias
        has_bias = conv.bias is not None

        C_in = conv.in_channels
        C_out = conv.out_channels
        KH, KW = conv.kernel_size
        stride, _ = conv.stride
        pad, _ = conv.padding
        H_in, W_in = x.shape[2], x.shape[3]

        return _launch_convT(x, weight, bias, has_bias, C_in, C_out, KH, KW, stride, pad, H_in, W_in)
