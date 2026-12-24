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
                 BLOCK_OC: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_hw = tl.program_id(0)
    pid_oc = tl.program_id(1)
    b = tl.program_id(2)

    out_h = (H + 2 * PH - KH) // SH + 1
    out_w = (Wd + 2 * PW - KW) // SW + 1
    out_w_blocks = (out_w + BLOCK_HW - 1) // BLOCK_HW

    oh_block = pid_hw // out_w_blocks
    ow_block = pid_hw % out_w_blocks

    oh0 = oh_block * BLOCK_HW
    ow0 = ow_block * BLOCK_HW

    oc = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oc_mask = oc < OC

    oh = oh0 + tl.arange(0, BLOCK_HW)
    ow = ow0 + tl.arange(0, BLOCK_HW)
    spatial_mask = (oh < out_h) & (ow < out_w)

    in_h = oh * SH - PH
    in_w = ow * SW - PW

    acc = tl.zeros((BLOCK_OC, BLOCK_HW, BLOCK_HW), dtype=X.dtype.element_ty)

    for kh in range(KH):
        for kw in range(KW):
            ih = in_h + kh
            iw = in_w + kw
            ih_mask = (ih >= 0) & (ih < H)
            iw_mask = (iw >= 0) & (iw < Wd)
            valid = spatial_mask & ih_mask[:, None] & iw_mask[None, :]

            for ic in range(IC):
                x_ptr = X + ((b * IC + ic) * H + ih) * Wd + iw
                x_tile = tl.load(x_ptr, mask=valid, other=0.0)
                w_ptr = W + oc * IC * KH * KW + ic * KH * KW + kh * KW + kw
                w_tile = tl.load(w_ptr, mask=oc_mask, other=0.0)
                acc += w_tile[:, None, None] * x_tile[None, :, :]

    bias = tl.load(Bias + oc, mask=oc_mask, other=0.0)
    acc += bias[:, None, None]

    out_ptr = Out + ((b * OC + oc) * out_h + oh) * out_w + ow
    out_mask = oc_mask[:, None, None] & spatial_mask[None, :, :]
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

        BLOCK_OC = 8
        BLOCK_HW = 32
        out_h_blocks = triton.cdiv(out_h, BLOCK_HW)
        out_w_blocks = triton.cdiv(out_w, BLOCK_HW)
        grid = (out_h_blocks * out_w_blocks, triton.cdiv(oc, BLOCK_OC), b)
        _conv_kernel[grid](logx, weight, bias, out,
                           ic, oc, h, w, self.kh, self.kw,
                           self.sh, self.sw, self.ph, self.pw,
                           BLOCK_OC=BLOCK_OC, BLOCK_HW=BLOCK_HW)
        return out
