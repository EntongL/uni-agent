import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_relu_kernel(X, W, Bias, Out,
                       N, C_in, C_out, H, Wd, K, pad,
                       BLOCK: tl.constexpr):
    # grid: (C_out, H*Wd, N)
    co = tl.program_id(0)
    hw = tl.program_id(1)
    n = tl.program_id(2)
    oh = hw // Wd
    ow = hw % Wd
    # accumulate over C_in and KxK
    acc = tl.zeros((1,), dtype=tl.float32)
    for ci in range(C_in):
        for kh in range(K):
            for kw in range(K):
                ih = oh + kh - pad
                iw = ow + kw - pad
                if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd):
                    # x[n, ci, ih, iw]
                    xval = tl.load(X + ((n * C_in + ci) * H + ih) * Wd + iw)
                    # w[co, ci, kh, kw]
                    wval = tl.load(W + ((co * C_in + ci) * K + kh) * K + kw)
                    acc += xval * wval
    bval = tl.load(Bias + co)
    res = acc + bval
    res = tl.maximum(res, 0.0)
    tl.store(Out + ((n * C_out + co) * H + oh) * Wd + ow, res)


@triton.jit
def _clamp_kernel(X, Out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, tl.minimum(vals, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        num_conv = 1 + layer_config[0]
        # weights: list of (W, Bias) per conv layer
        self._weights = []
        for i in range(num_conv):
            cin = in_channels if i == 0 else out_channels
            w = torch.randn(out_channels, cin, kernel_size, kernel_size,
                            dtype=torch.float32) * 0.1
            b = torch.zeros(out_channels, dtype=torch.float32)
            self._weights.append((w, b))

    def forward(self, x):
        x = x.to(torch.float32).contiguous()
        N, C_in, H, Wd = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        pad = self.padding
        cur = x
        cur_c = C_in
        for i, (w, b) in enumerate(self._weights):
            out = torch.empty((N, C_out, H, Wd), dtype=torch.float32,
                              device=x.device)
            grid = (C_out, H * Wd, N)
            _conv_relu_kernel[grid](cur, w, b, out,
                                    N, cur_c, C_out, H, Wd, K, pad,
                                    BLOCK=1, num_warps=1)
            cur = out
            cur_c = C_out
        result = torch.empty_like(cur)
        numel = cur.numel()
        BLOCK = 1024
        grid2 = ((numel + BLOCK - 1) // BLOCK,)
        _clamp_kernel[grid2](cur, result, numel, BLOCK=BLOCK, num_warps=4)
        return result
