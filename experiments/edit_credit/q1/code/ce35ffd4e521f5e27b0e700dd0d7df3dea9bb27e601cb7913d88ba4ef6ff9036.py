import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    X, W, B, Y,
    C_in, C_out,
    H_in, W_in, H_out, W_out,
    KH, KW,
    stride, pad,
    has_bias,
    NUM_SP,
    SP_BLOCK,
):
    bco = tl.program_id(0)
    b = bco // C_out
    co = bco % C_out

    ci = tl.arange(0, C_in)
    kkh = tl.arange(0, KH)
    kkw = tl.arange(0, KW)
    sb = tl.arange(0, SP_BLOCK)

    bias = tl.load(B + co) if has_bias else 0.0

    # weights for this output channel: [ci, kkh, kkw]
    w_ptrs = W + (co * C_in * KH * KW
                  + ci[:, None, None] * KH * KW
                  + kkh[None, :, None] * KW
                  + kkw[None, None, :])
    w = tl.load(w_ptrs)  # [C_in, KH, KW]

    NUM_SP_TILES = tl.cdiv(NUM_SP, SP_BLOCK)
    for t in tl.range(0, NUM_SP_TILES):
        sidx = t * SP_BLOCK + sb  # [SP_BLOCK]
        ho = sidx // W_out
        wo = sidx % W_out

        h_in = ho[:, None, None] * stride - pad + kkh[None, :, None]   # [SP,KH,1]
        w_in = wo[:, None, None] * stride - pad + kkw[None, None, :]   # [SP,1,KW]

        valid = ((h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in))  # [SP,KH,KW]
        h_in_cl = tl.where(valid, h_in, 0)
        w_in_cl = tl.where(valid, w_in, 0)

        # x gather: [SP, C_in, KH, KW]
        x_ptrs = (X + (b * C_in + ci[None, :, None, None]) * H_in * W_in
                  + h_in_cl[:, None, :, None] * W_in
                  + w_in_cl[:, None, None, :])
        x = tl.load(x_ptrs)  # [SP, C_in, KH, KW]
        x = tl.where(valid[:, None, :, :], x, 0.0)

        # sum over ci: [SP, KH, KW]
        prod = x * w[None, :, :, :]
        acc = tl.sum(prod, 1)  # [SP, KH, KW]
        # sum over kh,kw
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
    SP_BLOCK = 64

    grid = (NUM_BCO,)
    _convT_kernel[grid](
        x, weight, bias, out,
        C_in, C_out,
        H_in, W_in, H_out, W_out,
        KH, KW,
        stride, pad,
        has_bias,
        NUM_SP,
        SP_BLOCK,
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
