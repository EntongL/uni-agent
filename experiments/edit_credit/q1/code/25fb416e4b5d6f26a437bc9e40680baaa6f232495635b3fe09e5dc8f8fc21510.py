import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_relu_kernel(X, W, Bias, Out,
                       N, C_in, C_out, H, Wd, K, pad,
                       TOTAL, GRID):
    # Each program handles a strided subset of the TOTAL output pixels.
    # Flatten output index: idx -> n, co, oh, ow
    # idx = ((n * C_out + co) * H + oh) * Wd + ow
    num_progs = tl.num_programs(0)
    start = tl.program_id(0)
    step = num_progs
    for base in range(start, TOTAL, step):
        # decode idx
        ow = base % Wd
        tmp = base // Wd
        oh = tmp % H
        tmp = tmp // H
        co = tmp % C_out
        n = tmp // C_out
        acc = 0.0
        for ci in range(C_in):
            for kh in range(K):
                for kw in range(K):
                    ih = oh + kh - pad
                    iw = ow + kw - pad
                    if (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd):
                        xval = tl.load(X + ((n * C_in + ci) * H + ih) * Wd + iw)
                        wval = tl.load(W + ((co * C_in + ci) * K + kh) * K + kw)
                        acc += xval * wval
        bval = tl.load(Bias + co)
        res = acc + bval
        res = tl.where(res > 0.0, res, 0.0)
        tl.store(Out + base, res)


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
        N, C_in, H, Wd = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        pad = self.padding
        convs = [m for m in self.seq if isinstance(m, nn.Conv2d)]
        cur = x
        cur_c = C_in
        TOTAL = N * C_out * H * Wd
        GRID = 256
        for conv in convs:
            w = conv.weight
            b = conv.bias
            cin = w.shape[1]
            out = torch.empty((N, C_out, H, Wd), dtype=torch.float32,
                              device=x.device)
            _conv_relu_kernel[(GRID,)](cur, w, b, out,
                                       N, cin, C_out, H, Wd, K, pad,
                                       TOTAL, GRID,
                                       num_warps=1)
            cur = out
            cur_c = C_out
        result = torch.empty_like(cur)
        numel = cur.numel()
        BLOCK = 1024
        grid2 = ((numel + BLOCK - 1) // BLOCK,)
        _clamp_kernel[grid2](cur, result, numel, BLOCK=BLOCK, num_warps=4)
        return result
