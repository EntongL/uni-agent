import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logpad_kernel(x_ptr, pad_ptr, height, width, padded_w, hp, pad_h, pad_w,
                   total):
    num_p = tl.num_programs(0)
    p0 = tl.program_id(0)
    for idx in range(p0, total, num_p):
        val = tl.log(tl.load(x_ptr + idx))
        w = idx % width
        t = idx // width
        h = t % height
        plane = t // height
        dst = plane * hp * padded_w + (h + pad_h) * padded_w + (w + pad_w)
        tl.store(pad_ptr + dst, val)


@triton.jit
def _conv_kernel(pad_ptr, weight_ptr, bias_ptr, out_ptr,
                 in_channels, out_channels,
                 height, width, out_height, out_width,
                 kh, kw, pad_h, pad_w, padded_w,
                 total_tiles,
                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_OC: tl.constexpr):
    hp = height + 2 * pad_h
    plane_stride = hp * padded_w
    n_wtiles = tl.cdiv(out_width, BLOCK_W)
    num_p = tl.num_programs(0)
    p0 = tl.program_id(0)
    for t in range(p0, total_tiles, num_p):
        n_oh = tl.cdiv(out_height, BLOCK_H)
        n_oc = tl.cdiv(out_channels, BLOCK_OC)
        b = t // (n_oc * n_oh * n_wtiles)
        rem = t % (n_oc * n_oh * n_wtiles)
        oc_tile = rem // (n_oh * n_wtiles)
        rem2 = rem % (n_oh * n_wtiles)
        oh_t = rem2 // n_wtiles
        ow_t = rem2 % n_wtiles
        oh = oh_t * BLOCK_H
        ow = ow_t * BLOCK_W
        oc0 = oc_tile * BLOCK_OC

        oc_idx = oc0 + tl.arange(0, BLOCK_OC)
        oc_mask = oc_idx < out_channels
        acc = tl.zeros([BLOCK_OC, BLOCK_H, BLOCK_W], dtype=out_ptr.dtype.element_ty)

        for ic in range(in_channels):
            base = (b * in_channels + ic) * plane_stride
            for kh_i in range(kh):
                for kw_i in range(kw):
                    ih = oh + kh_i - pad_h
                    iw = ow + kw_i - pad_w
                    hidx = tl.arange(0, BLOCK_H) + ih
                    widx = tl.arange(0, BLOCK_W) + iw
                    m = (hidx[:, None] >= 0) & (hidx[:, None] < hp) & \
                        (widx[None, :] >= 0) & (widx[None, :] < padded_w)
                    xv = tl.load(pad_ptr + base + hidx[:, None] * padded_w + widx[None, :],
                                 mask=m, other=0.0)
                    wv = tl.load(weight_ptr + (oc_idx * in_channels + ic) * kh * kw
                                 + kh_i * kw + kw_i,
                                 mask=oc_mask, other=0.0)
                    acc += wv[:, None, None] * xv[None, :, :]

        oh_idx = oh + tl.arange(0, BLOCK_H)
        ow_idx = ow + tl.arange(0, BLOCK_W)
        omask = (oh_idx < out_height)[:, None] & (ow_idx < out_width)[None, :]
        biasv = tl.load(bias_ptr + oc_idx, mask=oc_mask, other=0.0)
        res = acc + biasv[:, None, None]
        out_base = (b * out_channels + oc_idx) * out_height * out_width
        tl.store(out_ptr + out_base[:, None, None]
                 + oh_idx[None, :, None] * out_width + ow_idx[None, None, :],
                 res, mask=oc_mask[:, None, None] & omask[None, :, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        out_height = (height + 2 * self.ph - self.kh) // self.sh + 1
        out_width = (width + 2 * self.pw - self.kw) // self.sw + 1
        padded_w = width + 2 * self.pw
        hp = height + 2 * self.ph
        device = x.device

        pad = torch.zeros((batch_size, in_channels, hp, padded_w),
                          dtype=x.dtype, device=device)
        _logpad_kernel[(256,)](
            x, pad, height, width, padded_w, hp, self.ph, self.pw,
            batch_size * in_channels * height * width)

        out = torch.empty((batch_size, out_channels, out_height, out_width),
                          dtype=x.dtype, device=device)
        BLOCK_H = 16
        BLOCK_W = 16
        BLOCK_OC = 8
        n_oh = (out_height + BLOCK_H - 1) // BLOCK_H
        n_ow = (out_width + BLOCK_W - 1) // BLOCK_W
        n_oc = (out_channels + BLOCK_OC - 1) // BLOCK_OC
        total_tiles = batch_size * n_oc * n_oh * n_ow
        _conv_kernel[(256,)](
            pad, weight, bias, out,
            in_channels, out_channels,
            height, width, out_height, out_width,
            self.kh, self.kw, self.ph, self.pw, padded_w,
            total_tiles,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return out
