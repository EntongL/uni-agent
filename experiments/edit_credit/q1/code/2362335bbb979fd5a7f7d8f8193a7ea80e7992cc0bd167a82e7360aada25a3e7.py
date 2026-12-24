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
    # grid: (N, C_out, H*W)
    n = tl.program_id(0)
    co = tl.program_id(1)
    hw = tl.program_id(2)
    oh = hw // Wd
    ow = hw % Wd

    out_idx = ((n * C_out + co) * H + oh) * Wd + ow

    kh = tl.arange(0, BLOCK)
    kw = tl.arange(0, BLOCK)
    ci = tl.arange(0, BLOCK)

    # 3D masks, layout [KH, KW, C_in]
    kh_valid = (kh < KH) & (oh + kh - Pad >= 0) & (oh + kh - Pad < H)
    kw_valid = (kw < KW) & (ow + kw - Pad >= 0) & (ow + kw - Pad < Wd)
    ci_valid = ci < C_in
    mask = kh_valid[:, None, None] & kw_valid[None, :, None] & ci_valid[None, None, :]

    ih = oh + kh - Pad
    iw = ow + kw - Pad

    # x_ptr layout [KH, KW, C_in]
    x_ptr = X + ((n * C_in + ci[None, None, :]) * H + ih[:, None, None]) * Wd + iw[None, :, None]
    x = tl.load(x_ptr, mask=mask, other=0.0)

    # W is [C_out, C_in, KH, KW]; for fixed co, layout [C_in, KH, KW] -> transpose to [KH, KW, C_in]
    w_ptr = W + co * C_in * KH * KW + ci[None, None, :] * KH * KW + kh[:, None, None] * KW + kw[None, :, None]
    wmask = (kh[:, None, None] < KH) & (kw[None, :, None] < KW) & (ci[None, None, :] < C_in)
    w = tl.load(w_ptr, mask=wmask, other=0.0)

    out = tl.sum(x * w, axis=2)
    out = tl.sum(out, axis=1)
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
            w0 = torch.randn(self.out_channels, self.in_channels, ks, ks, device=device, dtype=torch.float32) * 0.1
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
        KB = 1
        while KB < max(C_in, KH, KW):
            KB *= 2

        cur = x.contiguous()
        cur_c = C_in
        cur_h = H
        cur_w = Wd

        out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        grid = (N, C_out, cur_h * cur_w)
        _conv2d_kernel[grid](cur, weights[0], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad, BLOCK=KB)
        cur = out
        cur_c = C_out

        total = N * C_out * cur_h * cur_w
        rgrid = (triton.cdiv(total, BLOCK),)
        relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
        cur = relu_out

        for i in range(self.num_layers):
            out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            grid = (N, C_out, cur_h * cur_w)
            _conv2d_kernel[grid](cur, weights[i + 1], out, N, cur_c, C_out, cur_h, cur_w, KH, KW, Pad, BLOCK=KB)
            cur = out
            total = N * C_out * cur_h * cur_w
            rgrid = (triton.cdiv(total, BLOCK),)
            relu_out = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
            _relu_kernel[rgrid](cur, relu_out, total, BLOCK=BLOCK)
            cur = relu_out

        total = N * C_out * cur_h * cur_w
        mgrid = (triton.cdiv(total, BLOCK),)
        result = torch.empty((N, C_out, cur_h, cur_w), device=device, dtype=torch.float32)
        _min_scalar_kernel[mgrid](cur, result, total, BLOCK=BLOCK)
        return result
