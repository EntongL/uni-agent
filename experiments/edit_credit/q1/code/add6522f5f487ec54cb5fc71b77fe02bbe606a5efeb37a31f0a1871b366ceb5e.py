import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_clamp_fwd(
    X, W, Bptr, OUT,
    BZ, KC,
    IH, IW, OH, OW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    IC_C: tl.constexpr,
    KH_C: tl.constexpr,
    KW_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_m = tl.program_id(2)

    n0 = pid_n * BN
    m0 = pid_m * BM

    offs_n = n0 + tl.arange(0, BN)
    offs_m = m0 + tl.arange(0, BM)

    out_h = offs_m // OW
    out_w = offs_m - out_h * OW

    valid_n = offs_n < KC
    valid_m = (out_h < OH) & (out_w < OW)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for ic in tl.static_range(IC_C):
        for kh in tl.static_range(KH_C):
            for kw in tl.static_range(KW_C):
                in_h = out_h * stride_h - pad_h + kh * dil_h
                in_w = out_w * stride_w - pad_w + kw * dil_w

                xvalid = valid_m & (in_h >= 0) & (in_h < IH) & (in_w >= 0) & (in_w < IW)

                x_base = (pid_b * IC_C + ic) * (IH * IW)
                xv = tl.load(X + x_base + in_h * IW + in_w, mask=xvalid, other=0.0)

                wv = tl.load(W + offs_n * (IC_C * KH_C * KW_C) + ic * (KH_C * KW_C) + kh * KW_C + kw,
                             mask=valid_n, other=0.0)

                acc += xv[:, None] * wv[None, :]

    if HAS_BIAS:
        bv = tl.load(Bptr + offs_n, mask=valid_n, other=0.0)
        acc += bv[None, :]

    acc = tl.minimum(tl.maximum(acc, 0.0), 1.0)

    out_idx = out_h * OW + out_w
    optrs = OUT + (pid_b * KC + offs_n[None, :]) * (OH * OW) + out_idx[:, None]
    omask = valid_n[None, :] & valid_m[:, None]
    tl.store(optrs, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.stride_h, self.stride_w = int(stride[0]), int(stride[1])
        else:
            self.stride_h = self.stride_w = int(stride)
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dil_h, self.dil_w = int(dilation[0]), int(dilation[1])
        else:
            self.dil_h = self.dil_w = int(dilation)
        self.has_bias = bool(bias)

        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            dilation=dilation, bias=bias
        )
        w_data = conv.weight.detach().clone().to(torch.float32).contiguous()
        self.register_buffer("_w_buf", w_data)
        if bias:
            b_data = conv.bias.detach().clone().to(torch.float32).contiguous()
            self.register_buffer("_b_buf", b_data)
        else:
            self.register_buffer("_b_buf", torch.zeros(1, dtype=torch.float32))

    def _get_hw(self, x):
        _, _, IH, IW = x.shape
        OH = (IH + 2 * self.pad_h - self.dil_h * (self.kh - 1) - 1) // self.stride_h + 1
        OW = (IW + 2 * self.pad_w - self.dil_w * (self.kw - 1) - 1) // self.stride_w + 1
        return IH, IW, OH, OW

    def forward(self, x):
        x32 = x.to(torch.float32).contiguous()
        BZ, IC, IH, IW = x32.shape
        OH, OW = self._get_hw(x32)[2:]
        KC = self.out_channels

        out = torch.empty((BZ, KC, OH, OW), device=x32.device, dtype=torch.float32)

        BM = 64
        BN = 32

        if BZ > 0 and KC > 0 and OH > 0 and OW > 0:
            grid = (BZ, triton.cdiv(KC, BN), triton.cdiv(OH * OW, BM))
            _conv2d_clamp_fwd[grid](
                x32, self._w_buf, self._b_buf, out,
                BZ, KC,
                IH, IW, OH, OW,
                self.stride_h, self.stride_w,
                self.pad_h, self.pad_w,
                self.dil_h, self.dil_w,
                IC_C=IC, KH_C=self.kh, KW_C=self.kw,
                HAS_BIAS=self.has_bias,
                BM=BM, BN=BN,
            )

        return out.to(x.dtype)
