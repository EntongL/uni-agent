import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Implicit-GEMM Conv2d (forward).  Each program computes a (C_out, pix) tile for
# one batch element over a fixed number of spatial output pixels (PIX).  No
# tl.trans / tl.dot / reshape are used, so the kernel stays portable: the
# accumulation is a gather + broadcast + tl.sum over (c_in, kh, kw).
# ---------------------------------------------------------------------------
@triton.jit
def _conv2d_fwd(X, W, Bias, Out,
                C_in, C_out, H_in, W_in, H_out, W_out,
                KH, KW, PAD,
                PIX: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.num_programs(0)
    b = pid // n
    r = pid % n
    pix_per = (H_out * W_out) // n
    pix_start = r * pix_per
    pix_end = tl.minimum(pix_start + pix_per, H_out * W_out)

    pix = pix_start + tl.arange(0, PIX)
    pix_mask = pix < (pix_end - pix_start)

    ho = pix // W_out
    wo = pix % W_out
    h_in = ho + (tl.arange(0, KH) - PAD)          # [pix, kh]
    w_in = wo + (tl.arange(0, KW) - PAD)          # [pix, kw]
    spatial = h_in[:, None] * W_in + w_in[None, :]  # [pix, kh, kw]
    spatial_mask = (h_in[:, None] >= 0) & (h_in[:, None] < H_in) & \
                   (w_in[None, :] >= 0) & (w_in[None, :] < W_in)

    co = tl.arange(0, C_out)
    ci = tl.arange(0, C_in)

    # xg[c_in, pix, kh, kw] -> X[b, c_in, h_in, w_in]
    x_addr = b * (C_in * H_in * W_in) + \
             ci[None, None, None, :] * (H_in * W_in) + \
             spatial[None, :, :, :]
    x_mask = spatial_mask[None, :, :, :] & pix_mask[None, :, None, None]
    xg = tl.load(X + x_addr, mask=x_mask, other=0.0)

    # wg[c_out, c_in, kh, kw] -> W[c_out, c_in, kh, kw]
    w_addr = co[:, None, None, None] * (C_in * KH * KW) + \
             ci[None, :, None, None] * (KH * KW) + \
             tl.arange(0, KH)[None, None, :, None] * KW + \
             tl.arange(0, KW)[None, None, None, :]
    wg = tl.load(W + w_addr)

    # accumulate over (c_in, kh, kw) -> [pix, c_out]
    acc = tl.sum(xg * wg[None, :, :, :], axis=(0, 2, 3))
    bias = tl.load(Bias + co)
    res = acc + bias[None, :]

    out_addr = b * (C_out * H_out * W_out) + \
               co[None, :] * (H_out * W_out) + \
               pix[:, None]
    out_mask = pix_mask[:, None]
    tl.store(Out + out_addr, res, mask=out_mask)


@triton.jit
def _relu_kernel(X, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(X + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _minimum_scalar_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr, VAL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(x, VAL)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

    def _conv(self, x, conv):
        B, C_in, H_in, W_in = x.shape
        C_out = conv.out_channels
        KH = KW = conv.kernel_size[0]
        PAD = conv.padding[0]
        H_out = (H_in + 2 * PAD - KH) // conv.stride[0] + 1
        W_out = (W_in + 2 * PAD - KW) // conv.stride[1] + 1
        out = torch.empty((B, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
        PIX = 8
        n = max(1, (H_out * W_out) // PIX)
        grid = (B * n,)
        _conv2d_fwd[grid](x, conv.weight, conv.bias, out,
                          C_in, C_out, H_in, W_in, H_out, W_out, KH, KW, PAD,
                          PIX=PIX, num_warps=4)
        return out

    def _relu(self, x):
        N = x.numel()
        B = 1024
        _relu_kernel[(triton.cdiv(N, B),)](x, N, BLOCK_SIZE=B)
        return x

    def forward(self, x):
        convs = [m for m in self.seq if isinstance(m, nn.Conv2d)]
        y = x
        for conv in convs:
            y = self._conv(y, conv)
            y = self._relu(y)
        out = torch.empty_like(y)
        N = y.numel()
        B = 1024
        _minimum_scalar_kernel[(triton.cdiv(N, B),)](y, out, N, BLOCK_SIZE=B, VAL=0.5)
        return out
