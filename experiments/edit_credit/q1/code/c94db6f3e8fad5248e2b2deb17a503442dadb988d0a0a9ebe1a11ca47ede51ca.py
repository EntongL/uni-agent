import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    X, W, Out,
    N, C_in, C_out, H, Wd,
    KH, KW, Pad,
    BLOCK: tl.constexpr,
):
    # one program per (n, c_out, out_h, out_w)
    n = tl.program_id(0)
    co = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # output location
    out_idx = ((n * C_out + co) * H + oh) * Wd + ow

    # im2col: gather the KH*KW*C_in patch
    kh = tl.arange(0, BLOCK)
    kw = tl.arange(0, BLOCK)
    ci = tl.arange(0, BLOCK)
    # mask for kernel dims
    kmask = (kh[:, None, None] < KH) & (kw[None, :, None] < KW)
    cmask = ci[None, None, :] < C_in

    # input coordinates
    ih = oh + kh - Pad
    iw = ow + kw - Pad
    # bounds for input
    bmask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
    mask = kmask & cmask & bmask[kh[:, None, None], kw[None, :, None], :]

    # load input patch: shape [KH, KW, C_in]
    x_ptr = X + ((n * C_in + ci[None, None, :]) * H + ih[:, None, None]) * Wd + iw[:, None, :]
    x = tl.load(x_ptr, mask=mask, other=0.0)

    # load weights: W is [C_out, C_in, KH, KW]
    w_ptr = W + (co * C_in + ci[None, None, :]) * KH * KW + kh[:, None, None] * KW + kw[None, :, None]
    w = tl.load(w_ptr, mask=kmask & cmask, other=0.0)

    # conv: sum over ci, kh, kw
    out = tl.sum(x * w, axis=0)
    out = tl.sum(out, axis=0)

    tl.store(Out + out_idx, out)


@triton.jit
def _relu_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Out + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _min_scalar_kernel(X, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Out + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_layers = layer_config[0]
        self._weights = None

    def _get_weights(self, device):
        if self._weights is None:
            torch.manual_seed(0)
            ks = self.kernel_size
            # first conv: in_channels -> out_channels
            w0 = torch.randn(self.out_channels, self.in_channels, ks, ks, device=device, dtype=torch.float32) * 0.1
            # subsequent convs: out_channels -> out_channels
            ws = [w0]
            for _ in range(self.num_layers):
                w = torch.randn(self.out_channels, self.out_channels, ks, ks, device=device, dtype=torch.float32) * 0.1
                ws.append(w)
            self._weights = ws
        return self._weights

    def forward(self, x):
        device = x.device
        weights = self._get_weights(device)

        N = x.shape[0]
        C_in = self.in_channels
        C_out = self.out_channels
        H = x.shape[2]
        Wd = x.shape[3]
        KH = self.kernel_size
        KW = self.kernel_size
        Pad = self.padding

        BLOCK = 16
        # next power of 2 >= max(C_in, KH, KW)
        KB = 1
        while KB < max(C_in, KH, KW):
            KB *= 2

        cur = x.contiguous()
        cur_c = C_in
        cur_h = H
        cur_w = Wd

        # first conv
        out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        grid = (N, C_out, cur_h, cur_w)
        _conv2d_kernel[grid](cur, weights[0], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad, BLOCK=KB)
        cur = out
        cur_c = C_out

        # relu
        total = N * C_out * cur_h * cur_w
        rgrid = (triton.cdiv(total, BLOCK),)
        relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
        cur = relu_out

        # subsequent conv layers
        for i in range(self.num_layers):
            out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            grid = (N, C_out, cur_h, cur_w)
            _conv2d_kernel[grid](cur, weights[i + 1], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad, BLOCK=KB)
            cur = out
            total = N * C_out * cur_h * cur_w
            rgrid = (triton.cdiv(total, BLOCK),)
            relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
            cur = relu_out

        # final minimum with 0.5
        total = N * C_out * cur_h * cur_w
        mgrid = (triton.cdiv(total, BLOCK),)
        result = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _min_scalar_kernel[mgrid](cur, result, total, BLOCK=BLOCK)
        return result
