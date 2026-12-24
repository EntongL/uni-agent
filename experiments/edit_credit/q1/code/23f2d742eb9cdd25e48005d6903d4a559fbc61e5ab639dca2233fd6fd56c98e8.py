import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, tl.log(x), mask=mask)


@triton.jit
def _conv_kernel(X, W, Bias, Out,
                 IC, OC, H, Wd, KH, KW, SH, SW, PH, PW,
                 OUT_H, OUT_W,
                 BLOCK_OC: tl.constexpr, BLOCK_OW: tl.constexpr):
    # Grid: (out_h, out_w_blocks, oc_blocks * batch)
    oh = tl.program_id(0)
    ow_block = tl.program_id(1)
    pid_ocb = tl.program_id(2)

    num_oc_blocks = (OC + BLOCK_OC - 1) // BLOCK_OC
    b = pid_ocb // num_oc_blocks
    oc_block = pid_ocb % num_oc_blocks

    oc = oc_block * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC

    ow0 = ow_block * BLOCK_OW
    ow = ow0 + tl.arange(0, BLOCK_OW)
    ow_mask = ow < OUT_W

    # For each output pixel (oh, ow), compute the convolution
    # in_h = oh * SH - PH, in_w = ow * SW - PW
    in_w = ow * SW - PW  # [BLOCK_OW]

    acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=X.dtype.element_ty)

    for kh in range(KH):
        ih = oh * SH - PH + kh
        if (ih >= 0) & (ih < H):
            for kw in range(KW):
                iw = in_w + kw  # [BLOCK_OW]
                iw_mask = (iw >= 0) & (iw < Wd)
                valid = ow_mask & iw_mask  # [BLOCK_OW]

                for ic in range(IC):
                    # load input: [BLOCK_OW]
                    x_ptr = X + ((b * IC + ic) * H + ih) * Wd + iw
                    x_tile = tl.load(x_ptr, mask=valid, other=0.0)  # [BLOCK_OW]
                    # load weight: [BLOCK_OC]
                    w_ptr = W + oc * IC * KH * KW + ic * KH * KW + kh * KW + kw
                    w_tile = tl.load(w_ptr, mask=oc_mask, other=0.0)  # [BLOCK_OC]
                    acc += w_tile[:, None] * x_tile[None, :]

    bias = tl.load(Bias + oc, mask=oc_mask, other=0.0)  # [BLOCK_OC]
    acc += bias[:, None]

    # store: out[b, oc, oh, ow]
    out_ptr = Out + (b * OC + oc)[:, None] * (OUT_H * OUT_W) + oh * OUT_W + ow[None, :]
    out_mask = oc_mask[:, None] & ow_mask[None, :]
    tl.store(out_ptr, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        logx = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid_log = (triton.cdiv(n, BLOCK),)
        _log_kernel[grid_log](x, logx, n, BLOCK=BLOCK)

        b, ic, h, w = x.shape
        oc = self.out_channels
        out_h = (h + 2 * self.ph - self.kh) // self.sh + 1
        out_w = (w + 2 * self.pw - self.kw) // self.sw + 1

        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.has_bias else torch.zeros(oc, device=x.device, dtype=x.dtype)

        out = torch.empty((b, oc, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_OC = 64
        BLOCK_OW = 32
        num_ow_blocks = triton.cdiv(out_w, BLOCK_OW)
        num_oc_blocks = triton.cdiv(oc, BLOCK_OC)
        grid = (out_h, num_ow_blocks, num_oc_blocks * b)
        _conv_kernel[grid](logx, weight, bias, out,
                           ic, oc, h, w, self.kh, self.kw,
                           self.sh, self.sw, self.ph, self.pw,
                           out_h, out_w,
                           BLOCK_OC=BLOCK_OC, BLOCK_OW=BLOCK_OW)
        return out
