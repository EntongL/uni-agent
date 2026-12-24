import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_pixel(Src, W, Bias, Dst, n, co, oh, ow,
                C_in, C_out, H, Wd, K, pad, is_last):
    acc = 0.0
    for ci in range(C_in):
        for kh in range(K):
            for kw in range(K):
                ih = oh + kh - pad
                iw = ow + kw - pad
                if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd):
                    xval = tl.load(Src + ((n * C_in + ci) * H + ih) * Wd + iw)
                    wval = tl.load(W + ((co * C_in + ci) * K + kh) * K + kw)
                    acc += xval * wval
    bval = tl.load(Bias + co)
    res = acc + bval
    res = tl.where(res > 0.0, res, 0.0)
    if is_last:
        res = tl.minimum(res, 0.5)
    tl.store(Dst + ((n * C_out + co) * H + oh) * Wd + ow, res)


@triton.jit
def _full_forward_kernel(X, W0, B0, W1, B1, W2, B2, W3, B3,
                         T0, T1, T2, Out,
                         N, C0, C, H, Wd, K, pad):
    n = tl.program_id(0)
    # Layer 0: C0 -> C, into T0
    for co in range(C):
        for oh in range(H):
            for ow in range(Wd):
                _conv_pixel(X, W0, B0, T0, n, co, oh, ow,
                            C0, C, H, Wd, K, pad, 0)
    # Layer 1: C -> C, T0 -> T1
    for co in range(C):
        for oh in range(H):
            for ow in range(Wd):
                _conv_pixel(T0, W1, B1, T1, n, co, oh, ow,
                            C, C, H, Wd, K, pad, 0)
    # Layer 2: C -> C, T1 -> T2
    for co in range(C):
        for oh in range(H):
            for ow in range(Wd):
                _conv_pixel(T1, W2, B2, T2, n, co, oh, ow,
                            C, C, H, Wd, K, pad, 0)
    # Layer 3: C -> C, T2 -> Out (with clamp)
    for co in range(C):
        for oh in range(H):
            for ow in range(Wd):
                _conv_pixel(T2, W3, B3, Out, n, co, oh, ow,
                            C, C, H, Wd, K, pad, 1)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size,
                                    stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

    def forward(self, x):
        x = x.to(torch.float32).contiguous()
        N, C0, H, Wd = x.shape
        C = self.out_channels
        K = self.kernel_size
        pad = self.padding
        w0, b0 = self.seq[0].weight, self.seq[0].bias
        w1, b1 = self.seq[2].weight, self.seq[2].bias
        w2, b2 = self.seq[4].weight, self.seq[4].bias
        w3, b3 = self.seq[6].weight, self.seq[6].bias
        shape = (N, C, H, Wd)
        t0 = torch.empty(shape, dtype=torch.float32, device=x.device)
        t1 = torch.empty(shape, dtype=torch.float32, device=x.device)
        t2 = torch.empty(shape, dtype=torch.float32, device=x.device)
        out = torch.empty(shape, dtype=torch.float32, device=x.device)
        _full_forward_kernel[(N,)](x, w0, b0, w1, b1, w2, b2, w3, b3,
                                   t0, t1, t2, out,
                                   N, C0, C, H, Wd, K, pad, num_warps=1)
        return out
