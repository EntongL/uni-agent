import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ct_neg_kernel(
    X, W, B, OUT,
    N, H, Wd, OH, OW,
    HAS_BIAS: tl.constexpr,
    CIN: tl.constexpr,
    COUT: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_ohow = tl.program_id(2)
    pid_oh = pid_ohow // OW
    pid_ow = pid_ohow % OW

    c = tl.arange(0, CIN)
    ones = tl.full((CIN,), 1)

    if HAS_BIAS:
        bias = tl.load(B + pid_co)
        acc = tl.full((CIN,), 0) + bias
    else:
        acc = tl.full((CIN,), 0)
    for kh in tl.static_range(K):
        ih = pid_oh + (kh + P) - S
        for kw in tl.static_range(K):
            iw = pid_ow + (kw + P) - S
            if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd):
                xrow = tl.load(X + (pid_b * CIN + c) * H * Wd + ih * Wd + iw)
                wcol = tl.load(W + (c * COUT + pid_co) * K * K + kh * K + kw)
                acc += xrow * wcol
    val = tl.sum(acc * ones)
    out_addr = ((pid_b * COUT + pid_co) * OH + pid_oh) * OW + pid_ow
    tl.store(OUT + out_addr, -val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.has_bias = bool(bias)
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        if self.has_bias:
            w = self.conv_transpose.weight
            b = self.conv_transpose.bias
        else:
            w = self.conv_transpose.weight
            b = x.new_zeros(self.out_channels)

        cin = self.in_channels
        cout = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding

        N, _, H, Wd = x.shape
        OH = (H - 1) * S - 2 * P + K + OP
        OW = (Wd - 1) * S - 2 * P + K + OP

        x = x.contiguous()
        w = w.contiguous()

        out = torch.empty((N, cout, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N, cout, OH * OW)
        _ct_neg_kernel[grid](
            x, w, b, out,
            N, H, Wd, OH, OW,
            HAS_BIAS=self.has_bias,
            CIN=cin, COUT=cout, K=K, S=S, P=P,
        )
        return out
