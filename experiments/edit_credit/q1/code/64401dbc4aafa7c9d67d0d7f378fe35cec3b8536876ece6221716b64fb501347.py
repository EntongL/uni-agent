import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    height, width, out_height, out_width,
    kh, kw, stride_h, stride_w,
    pad_h, pad_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_count = tl.cdiv(out_height, BLOCK_H) * tl.cdiv(out_width, BLOCK_W)
    oc_tile_count = tl.cdiv(out_channels, BLOCK_OC)
    per_oc = tile_count
    per_batch = oc_tile_count * tile_count

    b = pid // per_batch
    rem = pid % per_batch
    oc_tile = rem // tile_count
    rem2 = rem % tile_count
    oh = (rem2 // tl.cdiv(out_width, BLOCK_W)) * BLOCK_H
    ow = (rem2 % tl.cdiv(out_width, BLOCK_W)) * BLOCK_W

    oc0 = oc_tile * BLOCK_OC

    for kh_i in range(kh):
        for kw_i in range(kw):
            ih = oh + kh_i - pad_h
            iw = ow + kw_i - pad_w
            h_mask = (ih >= 0) & (ih < height) & (oh < out_height)
            w_mask = (iw >= 0) & (iw < width) & (ow < out_width)
            valid = h_mask & w_mask
            for ic in range(in_channels):
                for oc_i in range(0, BLOCK_OC):
                    oc = oc0 + oc_i
                    w_val = tl.load(weight_ptr + (oc * in_channels + ic) * kh * kw
                                     + kh_i * kw + kw_i)
                    xv = tl.log(tl.load(x_ptr + ((b * in_channels + ic) * height + ih) * width + iw,
                                        mask=valid, other=0.0))
                    out_idx = ((b * out_channels + oc) * out_height + oh) * out_width + ow
                    tl.store(out_ptr + out_idx,
                             tl.load(out_ptr + out_idx) + w_val * xv,
                             mask=(oh < out_height) & (ow < out_width))


@triton.jit
def _init_out(out_ptr, bias_ptr, out_channels, out_height, out_width,
              BLOCK_OC: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hw_count = tl.cdiv(out_height * out_width, BLOCK_HW)
    oc = (pid // hw_count) * BLOCK_OC
    hw = (pid % hw_count) * BLOCK_HW
    hw_idx = tl.arange(0, BLOCK_HW)
    hw_mask = hw_idx < out_height * out_width
    for oc_i in range(0, BLOCK_OC):
        b_val = tl.load(bias_ptr + oc + oc_i)
        tl.store(out_ptr + (oc + oc_i) * out_height * out_width + hw,
                 tl.full([BLOCK_HW], b_val, dtype=out_ptr.dtype.element_ty),
                 mask=hw_mask)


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
        out = torch.empty((batch_size, out_channels, out_height, out_width),
                          dtype=x.dtype, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 32
        BLOCK_OC = 4
        grid_init = ((out_channels // BLOCK_OC) * ((out_height * out_width + 4095) // 4096),)
        _init_out[grid_init](out, bias, out_channels, out_height, out_width,
                             BLOCK_OC=BLOCK_OC, BLOCK_HW=4096)

        grid = (batch_size * (out_channels // BLOCK_OC)
                * ((out_height + BLOCK_H - 1) // BLOCK_H) * ((out_width + BLOCK_W - 1) // BLOCK_W),)
        _conv2d_kernel[grid](
            x, weight, bias, out,
            batch_size, in_channels, out_channels,
            height, width, out_height, out_width,
            self.kh, self.kw, self.sh, self.sw,
            self.ph, self.pw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return out
