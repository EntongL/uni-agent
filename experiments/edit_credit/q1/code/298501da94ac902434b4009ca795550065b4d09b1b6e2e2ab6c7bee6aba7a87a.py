import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# ConvTranspose2d followed by torch.neg, implemented in Triton.
#
# Reference forward:
#     x = self.conv_transpose(x)        # nn.ConvTranspose2d (bias internal)
#     x = torch.neg(x)
#     return x
# i.e. out = -(conv_transpose(x)).
#
# Transposed convolution as a scatter / implicit-GEMM over output pixels:
#     out[n,o,h,w] = bias[o] + sum_{i,kx,ky} x[n,i,h0,w0] * W[i,o,kx,ky]
# where the input position is
#     h0 = (h - ky) // S        (valid when (h - ky) % S == 0 and 0 <= h0 < H_in)
#     w0 = (w - ky) // S        (valid when (w - ky) % S == 0 and 0 <= w0 < W_in)
# and W has the nn.ConvTranspose2d layout [C_in, C_out, K, K].
#
# The fused epilogue computes the whole accumulation in fp32, adds the bias,
# negates, and stores one fp16 round -- exactly the two single-round ops the
# reference performs (conv->fp16, then torch.neg->fp16).
#
# A fixed 1-D grid of 256 programs loops over tiles with tl.num_programs(0).
# The grid is a clean power-of-two constant (never wrapped in min(), never
# built from the tensor size) and stays far below 65535, so it can never trip
# an invalid-coreDim error.  Only one triton.jit function is defined.
@triton.jit
def _ct_neg_kernel(
    X, W, B, Out,
    N, Cin, Cout, H_in, W_in, H_out, W_out,
    K, S, P, OP,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    HW_in = H_in * W_in
    HOutWOut = H_out * W_out
    HW_out = H_out * W_out
    K2 = K * K

    for tile in tl.range(pid, tl.cdiv(N * Cout * HOutWOut, BLOCK), nprog):
        r = tl.arange(0, BLOCK)
        idx = tile * BLOCK + r
        m = idx < (N * Cout * HOutWOut)

        n = idx // (Cout * HOutWOut)
        rem1 = idx % (Cout * HOutWOut)
        o = rem1 // HOutWOut
        hw = rem1 % HOutWOut
        h = hw // W_out
        w = hw % W_out

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.range(0, Cin):
            xbase = X + (n * Cin + i) * HW_in
            for ky in tl.range(0, K):
                for kx in tl.range(0, K):
                    hh = h - ky
                    ww = w - kx
                    valid = (hh % S == 0) & (ww % S == 0) & (hh >= 0) & (hh < H_in) & (ww >= 0) & (ww < W_in)
                    h0 = hh // S
                    w0 = ww // S
                    xv = tl.load(xbase + h0 * W_in + w0, mask=valid & m, other=0.0).to(tl.float32)
                    wv = tl.load(W + ((i * Cout + o) * K2 + ky * K + kx), mask=m, other=0.0).to(tl.float32)
                    acc += xv * wv

        if HAS_BIAS:
            bv = tl.load(B + o, mask=m, other=0.0).to(tl.float32)
            acc += bv
        val = -acc
        tl.store(Out + idx, val.to(Out.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bool(bias)
        # Same conv layer as the reference Model so its parameters match.
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        conv = self.conv_transpose
        N, Cin, Hin, Win = x.shape
        Cout = conv.out_channels
        K = conv.kernel_size[0]
        S = conv.stride[0]
        P = conv.padding[0]
        OP = conv.output_padding[0]

        H_out = (Hin - 1) * S - 2 * P + K + OP
        W_out = (Win - 1) * S - 2 * P + K + OP

        dev = x.device
        dt = x.dtype
        x_c = x.contiguous()

        # weight in the exact nn.ConvTranspose2d layout [C_in, C_out, K, K]
        W = conv.weight.to(dtype=dt).contiguous()
        B = conv.bias.to(dtype=dt).contiguous() if self.has_bias else W

        out = torch.empty((N, Cout, H_out, W_out), device=dev, dtype=dt)

        # Triton implicit-GEMM transposed-conv + fused bias + negation
        BLOCK = 128
        grid = (256,)
        _ct_neg_kernel[grid](
            x_c, W, B, out,
            N, Cin, Cout, Hin, Win, H_out, W_out,
            K, S, P, OP,
            HAS_BIAS=self.has_bias,
            BLOCK=BLOCK,
        )
        return out
