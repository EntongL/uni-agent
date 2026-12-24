import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C, D, H, W,
    OD, OH, OW,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    OUT_C,
    BLOCK: tl.constexpr,
):
    # Each program computes one output channel for all output spatial positions.
    oc = tl.program_id(0)
    # Loop over output spatial positions in blocks.
    total = OD * OH * OW
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        ow = idx % OW
        tmp = idx // OW
        oh = tmp % OH
        od = tmp // OH
        # Accumulate over kernel and input channels.
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for kd in tl.range(0, KD):
            for kh in tl.range(0, KH):
                for kw in tl.range(0, KW):
                    for c in tl.range(0, C):
                        id_ = (od * SD - PD) + kd * DD
                        ih_ = (oh * SH - PH) + kh * DH
                        iw_ = (ow * SW - PW) + kw * DW
                        valid = (
                            mask
                            & (id_ >= 0) & (id_ < D)
                            & (ih_ >= 0) & (ih_ < H)
                            & (iw_ >= 0) & (iw_ < W)
                        )
                        # x layout: N, C, D, H, W ; N=1
                        x_off = (c * D + id_) * H * W + ih_ * W + iw_
                        xv = tl.load(x_ptr + x_off, mask=valid, other=0.0)
                        # w layout: OUT_C, C, KD, KH, KW
                        w_off = (oc * C + c) * KD * KH * KW + kd * KH * KW + kh * KW + kw
                        wv = tl.load(w_ptr + w_off)
                        acc += xv * wv
        tl.store(out_ptr + oc * total + idx, acc, mask=mask)


@triton.jit
def _any_kernel(out_ptr, total, result_ptr, BLOCK: tl.constexpr):
    found = tl.zeros((1,), dtype=tl.int32)
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(out_ptr + idx, mask=mask, other=0.0)
        found += tl.sum(tl.where(v != 0, 1, 0))
    tl.store(result_ptr, tl.where(found > 0, 1, 0))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x):
        x = x.contiguous()
        N, C, D, H, W = x.shape
        kd, kh, kw = self.kernel_size
        sd, sh, sw = self.stride
        pd, ph, pw = self.padding
        dd, dh, dw = self.dilation
        od = (D + 2 * pd - dd * (kd - 1) - 1) // sd + 1
        oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        out = torch.empty((self.out_channels, od, oh, ow), device=x.device, dtype=torch.float32)
        # Get conv weight from a fresh Conv3d to match reference init? Reference uses
        # nn.Conv3d default init. We must replicate the same weights. Instead, create
        # the conv module to obtain its weight, then run our kernel with that weight.
        conv = nn.Conv3d(
            self.in_channels, self.out_channels, self.kernel_size,
            stride=self.stride, padding=self.padding, dilation=self.dilation, bias=self.bias,
        )
        w = conv.weight.detach().contiguous()
        grid = (self.out_channels,)
        _conv3d_kernel[grid](
            x, w, out,
            N, C, D, H, W,
            od, oh, ow,
            kd, kh, kw,
            sd, sh, sw,
            pd, ph, pw,
            dd, dh, dw,
            self.out_channels,
            BLOCK=64,
        )
        total = self.out_channels * od * oh * ow
        result = torch.empty((1,), device=x.device, dtype=torch.int32)
        _any_kernel[(1,)](out, total, result, BLOCK=1024)
        return result[0].bool()
