import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for ConvTranspose2d / Conv2d / ReLU.
# Grid is always <= 3 axes.  The channel dimension is mapped to grid axis 2
# (small here: OC<=32) so we never need a program_id loop (which this Triton
# build does not support); all small spatial/channel dims use static_range.
# ---------------------------------------------------------------------------
@triton.jit
def _conv_transpose_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                           C, OC, KH, KW, S, PH, PW,
                           H, W, OH, OW, N,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # n * OH + oh
    owb = tl.program_id(1)          # ow block
    oc = tl.program_id(2)           # output channel
    n = pid // OH
    oh = pid % OH
    base_n = n * H * W
    base_o = n * OC * OH * OW

    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    ow_base = tl.arange(0, BLOCK_SIZE)
    for c in tl.static_range(C):
        for kh in tl.static_range(KH):
            ih = (oh + PH - kh) // S
            in_h = (oh + PH - kh) % S == 0
            for kw in tl.static_range(KW):
                iw = (oh + PW - kw) // S
                in_w = (oh + PW - kw) % S == 0
                iwv = iw + ow_base
                mask = (ih >= 0) & (ih < H) & (iwv >= 0) & (iwv < W) & in_h & in_w
                xv = tl.load(x_ptr + (base_n + c * H * W) + ih * W + iwv,
                             mask=mask, other=0.0)
                wv = tl.load(w_ptr + (oc * C + c) * KH * KW + kh * KW + kw)
                acc += xv * wv
    bias = tl.load(bias_ptr + oc)
    out = acc + bias
    outv = oh * OW + ow_base
    mask = outv < OW
    tl.store(out_ptr + base_o + oc * OH * OW + outv, out, mask=mask)


@triton.jit
def _conv2d_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                   C, OC, KH, KW, P,
                   H, W, OH, OW, N,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # n * OH + oh
    owb = tl.program_id(1)          # ow block
    oc = tl.program_id(2)           # output channel
    n = pid // OH
    oh = pid % OH
    base_n = n * H * W
    base_o = n * OC * OH * OW

    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    ow_base = tl.arange(0, BLOCK_SIZE)
    for c in tl.static_range(C):
        for kh in tl.static_range(KH):
            ih = oh - P + kh
            in_h = (ih >= 0) & (ih < H)
            for kw in tl.static_range(KW):
                iw = ow_base + (oh - P + kw)
                mask = in_h & (iw >= 0) & (iw < W)
                xv = tl.load(x_ptr + (base_n + c * H * W) + ih * W + iw,
                             mask=mask, other=0.0)
                wv = tl.load(w_ptr + (oc * C + c) * KH * KW + kh * KW + kw)
                acc += xv * wv
    bias = tl.load(bias_ptr + oc)
    out = acc + bias
    outv = oh * OW + ow_base
    mask = outv < OW
    tl.store(out_ptr + base_o + oc * OH * OW + outv, out, mask=mask)


@triton.jit
def _relu_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.maximum(x, 0.0), mask=mask)


def _conv_transpose(x, w, bias, stride, padding, output_padding):
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    S = stride
    PH, PW = (padding, padding) if isinstance(padding, int) else tuple(padding)
    OH = (H - 1) * S - 2 * PH + KH + output_padding
    OW = (W - 1) * S - 2 * PW + KW + output_padding
    out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
    BLOCK = 64
    n_ow_blocks = triton.cdiv(OW, BLOCK)
    grid = (N * OH, n_ow_blocks, OC)
    _conv_transpose_kernel[grid](x, w, bias, out,
                                 C, OC, KH, KW, S, PH, PW,
                                 H, W, OH, OW, N, BLOCK_SIZE=BLOCK)
    return out


def _conv2d(x, w, bias, padding):
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    P = padding
    OH = H + 2 * P - KH + 1
    OW = W + 2 * P - KW + 1
    out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
    BLOCK = 64
    n_ow_blocks = triton.cdiv(OW, BLOCK)
    grid = (N * OH, n_ow_blocks, OC)
    _conv2d_kernel[grid](x, w, bias, out,
                         C, OC, KH, KW, P, H, W, OH, OW, N, BLOCK_SIZE=BLOCK)
    return out


def _relu(x):
    out = torch.empty_like(x)
    numel = x.numel()
    BLOCK = 1024
    grid = (triton.cdiv(numel, BLOCK),)
    _relu_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, module_dict):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding)
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        x = _conv_transpose(x, self.conv_transpose.weight, self.conv_transpose.bias,
                            self.conv_transpose.stride[0],
                            self.conv_transpose.padding[0],
                            self.conv_transpose.output_padding[0])
        for name, module in self.module_dict.items():
            if isinstance(module, nn.Conv2d):
                x = _conv2d(x, module.weight, module.bias, module.padding[0])
            elif isinstance(module, nn.ReLU):
                x = _relu(x)
            else:
                x = module(x)
        return x
