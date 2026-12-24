import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convT_gather(
    X, W, BIAS, OUT,
    Cin, Cout,
    Hin, Win,
    Ho, Wo,
    kH, kW,
    stride,
    pad,
    o_pad,
    BLOCK_N: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    b = tl.program_id(2)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
    n_in = n < Cout
    o_in = o < Wo

    acc = tl.zeros((BLOCK_N, BLOCK_O), dtype=tl.float32)

    for ic in range(0, Cin):
        xbase = ((b * Cin + ic) * Hin * Win)
        for kh in range(0, kH):
            for kw in range(0, kW):
                # per-pair input coords (n rows, o cols)
                xh = (o + pad) // stride - kh            # (O,)
                xw = (n + pad) // stride - kw            # (N,)
                xh2 = xh[None, :]                        # (1,O)
                xw2 = xw[:, None]                        # (N,1)
                valid = (xh2 >= 0) & (xh2 < Hin) & (xw2 >= 0) & (xw2 < Win)
                valid = valid & o_in[None, :] & n_in[:, None]
                xp = xbase + xh2 * Win + xw2
                x = tl.load(X + xp, mask=valid, other=0.0)          # (N,O)
                wp = ((ic * Cout + n) * kH + kh) * kW + kw          # (N,)
                w = tl.load(W + wp, mask=n_in, other=0.0)           # (N,)
                acc += x * w[:, None]

    o_pad_mask = o < (Wo - o_pad)
    omask = n_in[:, None] & (o_in & o_pad_mask)[None, :]

    biasv = tl.load(BIAS + n, mask=n_in, other=0.0)
    out = -(acc + biasv[:, None])

    op = ((b * Cout + n) * Ho + o) * Wo
    tl.store(OUT + op, out, mask=omask)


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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bias

    def forward(self, x):
        B, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        kH = self.kernel_size
        kW = self.kernel_size
        s = self.stride
        pad = self.padding
        o_pad = self.output_padding

        Ho = (Hin - 1) * s - 2 * pad + kH + o_pad
        Wo = (Win - 1) * s - 2 * pad + kW + o_pad

        out = torch.empty((B, Cout, Ho, Wo), device=x.device, dtype=x.dtype)

        w = self.conv_transpose.weight.contiguous()
        bias = self.conv_transpose.bias
        if bias is None:
            bias = torch.zeros(Cout, device=x.device, dtype=x.dtype)
        bias = bias.contiguous()
        x = x.contiguous()

        BN = 32
        BO = 32
        grid = (triton.cdiv(Cout, BN), triton.cdiv(Wo, BO), B)
        _convT_gather[grid](
            x, w, bias, out,
            Cin, Cout,
            Hin, Win,
            Ho, Wo,
            kH, kW,
            s,
            pad,
            o_pad,
            BN,
            BO,
        )
        return out
