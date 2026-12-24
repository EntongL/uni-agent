import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, out_ptr,
    batch, in_channels, out_channels,
    in_h, in_w, out_h, out_w,
    kh, kw,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    ow = pid % out_w
    oh = (pid // out_w) % out_h
    b = (pid // (out_w * out_h)) % batch
    oc = pid // (out_w * out_h * batch)

    in_h0 = oh * stride_h - pad_h
    in_w0 = ow * stride_w - pad_w

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for ic in range(0, in_channels):
        for kh_i in range(0, kh):
            for kw_i in range(0, kw):
                ih = in_h0 + kh_i * dil_h
                iw = in_w0 + kw_i * dil_w
                w_val = tl.load(w_ptr + ((oc * in_channels + ic) * kh * kw) + (kh_i * kw + kw_i))
                ih_off = ih + tl.arange(0, BLOCK_H)
                iw_off = iw + tl.arange(0, BLOCK_W)
                h_mask = (ih_off >= 0) & (ih_off < in_h)
                w_mask = (iw_off >= 0) & (iw_off < in_w)
                mask = h_mask[:, None] & w_mask[None, :]
                x_tile = tl.load(
                    x_ptr + ((b * in_channels + ic) * in_h) * in_w + ih_off[:, None] * in_w + iw_off[None, :],
                    mask=mask, other=0.0,
                )
                acc += x_tile * w_val

    out_off = ((b * out_channels + oc) * out_h) * out_w + tl.arange(0, BLOCK_H)[:, None] * out_w + tl.arange(0, BLOCK_W)[None, :]
    tl.store(out_ptr + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=(0, 0), dilation=(1, 1), bias=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.stride_h = self.stride_w = stride
        self.pad_h, self.pad_w = padding
        self.dil_h, self.dil_w = dilation
        # Match reference parameter names so state_dict can be transferred.
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, in_channels, in_h, in_w = x.shape
        out_channels = self.out_channels
        out_h = (in_h + 2 * self.pad_h - self.dil_h * (self.kh - 1) - 1) // self.stride_h + 1
        out_w = (in_w + 2 * self.pad_w - self.dil_w * (self.kw - 1) - 1) // self.stride_w + 1

        log2_x = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid_log2 = (triton.cdiv(n_elements, BLOCK),)
        _log2_kernel[grid_log2](x, log2_x, n_elements, BLOCK=BLOCK)

        weight = self.conv2d.weight.detach().contiguous()
        out = torch.empty(batch, out_channels, out_h, out_w, device=x.device, dtype=x.dtype)
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (out_h * out_w * batch * out_channels,)
        _conv2d_kernel[grid](
            log2_x, weight, out,
            batch, in_channels, out_channels,
            in_h, in_w, out_h, out_w,
            self.kh, self.kw,
            self.stride_h, self.stride_w,
            self.pad_h, self.pad_w,
            self.dil_h, self.dil_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
