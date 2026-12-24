import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, LogX, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(LogX + offs, tl.log(x), mask=mask)


@triton.jit
def _conv_kernel(LogX, Weight, Bias, Out,
                 N, H, W, Hout, Wout,
                 C_in, C_out, KH, KW,
                 pad_h, pad_w,
                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                 BLOCK_C: tl.constexpr, NTAP: tl.constexpr):
    pid = tl.program_id(0)
    total_rows = N * C_out * Hout
    bh = tl.arange(0, BLOCK_H)
    bw = tl.arange(0, BLOCK_W)
    kc = tl.arange(0, NTAP)
    kh = kc // KW
    kw = kc - kh * KW
    for row in range(pid, total_rows, tl.num_programs(0)):
        n = row // (C_out * Hout)
        rem = row % (C_out * Hout)
        co = rem // Hout
        oh = rem % Hout

        base = n * C_in * H * W
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ci in range(0, C_in, BLOCK_C):
            ih = oh + kh[None, :] - pad_h
            iw = bw[:, None] + kw[None, :] - pad_w
            xmask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            x = tl.load(LogX + base + (ci + kc)[None, :] * H * W
                        + ih * W + iw,
                        mask=xmask, other=0.0)
            for kw2 in tl.static_range(KW):
                for kh2 in tl.static_range(KH):
                    w_off = (co * KH + kh2) * KW + kw2
                    w_val = tl.load(Weight + w_off)
                    acc += w_val * tl.sum(tl.where((kh == kh2) & (kw == kw2), x, 0.0), axis=1)

        b_val = tl.load(Bias + co)
        result = acc + b_val

        out_h = oh + bh
        out_off = ((n * C_out + co) * Hout + out_h)[:, None] * Wout + bw[None, :]
        tl.store(Out + out_off, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        self.stride = stride
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        self.has_bias = bool(bias)
        self.conv2d = nn.Conv2d(in_channels, out_channels, (self.kh, self.kw),
                                stride=stride, padding=(self.pad_h, self.pad_w), bias=bias)

    def forward(self, x):
        x = x.contiguous()
        N, C_in, H, W = x.shape
        C_out = self.out_channels
        Hout = (H + 2 * self.pad_h - self.kh) // self.stride + 1
        Wout = (W + 2 * self.pad_w - self.kw) // self.stride + 1

        log_x = torch.empty_like(x)
        total = x.numel()
        _log_kernel[(total // 4096 + 1,)](x, log_x, total, BLOCK=4096)

        weight = self.conv2d.weight
        bias = self.conv2d.bias

        out = torch.empty((N, C_out, Hout, Wout), device=x.device, dtype=torch.float32)

        grid = (256,)
        _conv_kernel[grid](
            log_x, weight, bias, out,
            N, H, W, Hout, Wout,
            C_in, C_out, self.kh, self.kw,
            self.pad_h, self.pad_w,
            BLOCK_H=256, BLOCK_W=256, BLOCK_C=32, NTAP=16,
        )
        return out
