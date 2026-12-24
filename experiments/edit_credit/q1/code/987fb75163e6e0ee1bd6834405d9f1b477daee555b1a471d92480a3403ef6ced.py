import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _conv_transpose_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                           C, OC, KH, KW, S, PH, PW, OP,
                           H, W, OH, OW, N):
    n = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)
    oc = tl.program_id(3)

    # output channel oc, spatial (oh, ow)
    # y[oc,oh,ow] = sum_c sum_kh sum_kw w[oc,c,kh,kw] * x[c, ih, iw]
    #   where oh = S*ih + (kh - PH) and ow = S*iw + (kw - PW)
    #   => ih = (oh + PH - kh) / S, iw = (ow + PW - kw) / S
    # accumulate over c (channels) and over (kh,kw)
    acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for c in range(C):
        for kh in range(KH):
            for kw in range(KW):
                ih = (oh + PH - kh) // S
                iw = (ow + PW - kw) // S
                in_h = (oh + PH - kh) % S == 0
                in_w = (ow + PW - kw) % S == 0
                in_b = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & in_h & in_w
                xv = tl.load(x_ptr + ((n * C + c) * H + ih) * W + iw, mask=in_b, other=0.0)
                wv = tl.load(w_ptr + ((oc * C + c) * KH + kh) * KW + kw)
                acc += xv * wv
    bias = tl.load(bias_ptr + oc)
    out = acc + bias
    tl.store(out_ptr + ((n * OC + oc) * OH + oh) * OW + ow, out)


@triton.jit
def _conv2d_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                   C, OC, KH, KW, P,
                   H, W, OH, OW, N):
    n = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)
    oc = tl.program_id(3)
    # y[oc,oh,ow] = sum_c sum_kh sum_kw w[oc,c,kh,kw] * x[c, oh-P+kh, ow-P+kw]
    acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for c in range(C):
        for kh in range(KH):
            for kw in range(KW):
                ih = oh - P + kh
                iw = ow - P + kw
                in_b = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                xv = tl.load(x_ptr + ((n * C + c) * H + ih) * W + iw, mask=in_b, other=0.0)
                wv = tl.load(w_ptr + ((oc * C + c) * KH + kh) * KW + kw)
                acc += xv * wv
    bias = tl.load(bias_ptr + oc)
    out = acc + bias
    tl.store(out_ptr + ((n * OC + oc) * OH + oh) * OW + ow, out)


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
    grid = (N, OH, OW, OC)
    _conv_transpose_kernel[grid](x, w, bias, out,
                                 C, OC, KH, KW, S, PH, PW, output_padding,
                                 H, W, OH, OW, N)
    return out


def _conv2d(x, w, bias, padding):
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    P = padding
    OH = H + 2 * P - KH + 1
    OW = W + 2 * P - KW + 1
    out = torch.empty((N, OC, OH, OW), device=x.device, dtype=x.dtype)
    grid = (N, OH, OW, OC)
    _conv2d_kernel[grid](x, w, bias, out,
                         C, OC, KH, KW, P, H, W, OH, OW, N)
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
