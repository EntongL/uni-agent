import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_scatter_kernel(
    X, W, Y,
    B, C_in, H_in, W_in, C_out, H_out, W_out,
    K, S, P, OP,
    BLK: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)
    t = tl.program_id(2)

    # decode packed valid input region [ih0:ih1) x [iw0:iw1)
    r = tl.arange(0, BLK)
    ih0 = (t // W_in) * BLK
    iw0 = (t % W_in) * BLK
    ih1 = tl.minimum(ih0 + BLK, H_in)
    iw1 = tl.minimum(iw0 + BLK, W_in)
    cnt = (ih1 - ih0) * (iw1 - iw0)
    ih = ih0 + r // (iw1 - iw0)
    iw = iw0 + r % (iw1 - iw0)
    inmask = r < cnt
    base = n * (C_in * H_in * W_in)
    ybase = (n * C_out + co) * (H_out * W_out)

    for ic in tl.range(0, C_in):
        xv = tl.load(X + base + (ic * H_in) * W_in + ih * W_in + iw, mask=inmask, other=0.0)
        for kh in tl.range(0, K):
            for kw in tl.range(0, K):
                wv = tl.load(W + (co * C_in + ic) * (K * K) + kh * K + kw)
                oh = S * ih + kh - P
                ow = S * iw + kw - P
                ok = inmask & (oh >= 0) & (oh < H_out) & (ow >= 0) & (ow < W_out)
                tl.atomic_add(Y + ybase + oh * W_out + ow, xv * wv, mask=ok)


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
        W = self.conv_transpose.weight
        bias = self.conv_transpose.bias

        # bias pre-baked so every output cell holds a real value; atomic adds accumulate on top
        y0 = torch.zeros((B, C_out, H_out, W_out), device=dev, dtype=x.dtype)
        if bias is not None:
            y0 = y0 + bias.view(1, C_out, 1, 1)

        BLK = 32
        n_tile = triton.cdiv(H_in, BLK) * triton.cdiv(W_in, BLK)
        grid = (B, C_out, n_tile)
        _deconv_scatter_kernel[grid](
            x, W, y0,
            B, C_in, H_in, W_in, C_out, H_out, W_out,
            K, S, P, OP,
            BLK=BLK,
        )
        return y0
