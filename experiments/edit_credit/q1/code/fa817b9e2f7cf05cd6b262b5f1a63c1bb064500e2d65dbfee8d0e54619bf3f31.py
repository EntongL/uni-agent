import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose_kernel(
    X, W, B, OUT,
    N, Cin, Cout, H, Wd, KH, KW,
    stride, pad, opad,
    BM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc0 = pid_oc * BM
    oc_idx = oc0 + tl.arange(0, BM)
    oc_mask = oc_idx < Cout

    oh = pid_oh * 2
    ow = tl.arange(0, 32)
    ow_mask = ow < 64

    for i in range(0, Cin):
        x = tl.load(X + pid_n * Cin * H * Wd + i * H * Wd
                    + tl.arange(0, 32) * Wd + tl.arange(0, 32),
                    mask=(tl.arange(0, 32)[:, None] < H) & (tl.arange(0, 32)[None, :] < Wd),
                    other=0.0)
        w = tl.load(W + oc_idx[:, None] * KH * KW * Cin + i * KH * KW
                    + tl.arange(0, KH * KW)[None, :],
                    mask=oc_mask[:, None], other=0.0)
        # w shape [BM, KH*KW], x shape [H, Wd]
        # conv transpose: out[oc, oh, ow] = sum_i sum_kh,kw w[oc,i,kh,kw] * x[i, (oh-kh)*s+pad, (ow-kw)*s+pad]
        # accumulate into [BM, 64]
        acc = tl.zeros((BM, 64), dtype=tl.float32)
        for kh in range(0, KH):
            for kw in range(0, KW):
                # x index: ih = (oh - kh)*stride + pad, iw = (ow - kw)*stride + pad
                ih = (oh - kh) * stride + pad
                iw_base = (ow - kw) * stride + pad  # [64]
                if ih >= 0 and ih < H:
                    # gather x[i, ih, iw_base] for ow in [0,64)
                    iw = iw_base
                    xm = (iw >= 0) & (iw < Wd)
                    xv = tl.load(X + pid_n * Cin * H * Wd + i * H * Wd + ih * Wd + iw,
                                 mask=xm, other=0.0)
                    wk = tl.load(W + oc_idx * KH * KW * Cin + i * KH * KW + kh * KW + kw,
                                 mask=oc_mask, other=0.0)
                    acc += xv[None, :] * wk[:, None]
        OUT_ptr = OUT + pid_n * Cout * 64 * 64 + oc_idx[:, None] * 64 * 64 + oh * 64 + ow[None, :]
        tl.store(OUT_ptr, acc, mask=oc_mask[:, None] & ow_mask[None, :])


@triton.jit
def _relu_maxpool_kernel(
    IN, OUT,
    Cout,
    BM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc0 = pid_oc * BM
    oc_idx = oc0 + tl.arange(0, BM)
    oc_mask = oc_idx < Cout

    # output row = pid_oh, covers input rows 2*pid_oh, 2*pid_oh+1
    # output col c covers input cols 2*c, 2*c+1
    oh_in = 2 * pid_oh
    ow_in = tl.arange(0, 64) * 2  # 128 input cols -> 64 output cols
    # load 2x128 block
    row0 = tl.load(IN + pid_n * Cout * 64 * 64 + oc_idx[:, None] * 64 * 64 + oh_in * 64 + ow_in[None, :],
                   mask=oc_mask[:, None], other=0.0)
    row1 = tl.load(IN + pid_n * Cout * 64 * 64 + oc_idx[:, None] * 64 * 64 + (oh_in + 1) * 64 + ow_in[None, :],
                   mask=oc_mask[:, None], other=0.0)
    # relu
    row0 = tl.maximum(row0, 0.0)
    row1 = tl.maximum(row1, 0.0)
    # maxpool 2x2: pair adjacent cols
    r0 = tl.reshape(row0, (BM, 64, 2))
    r1 = tl.reshape(row1, (BM, 64, 2))
    m = tl.maximum(tl.maximum(r0[:, :, 0], r0[:, :, 1]), tl.maximum(r1[:, :, 0], r1[:, :, 1]))
    out = tl.load(BIAS, mask=oc_mask, other=0.0) if False else m
    tl.store(OUT + pid_n * Cout * 32 * 32 + oc_idx[:, None] * 32 * 32 + pid_oh * 32 + tl.arange(0, 32)[None, :],
             m, mask=oc_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )
        self.sequential = nn.Sequential(nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        x = x.contiguous()
        w = self.deconv.weight
        b = self.deconv.bias
        N, Cin, H, Wd = x.shape
        Cout = w.shape[0]
        KH = KW = w.shape[2]
        out = torch.empty((N, Cout, 64, 64), device=x.device, dtype=torch.float32)
        grid = (N, 32, Cout // 16)
        _conv_transpose_kernel[grid](
            x, w, b, out,
            N, Cin, Cout, H, Wd, KH, KW,
            self.deconv.stride[0], self.deconv.padding[0], self.deconv.output_padding[0],
            BM=16,
        )
        final = torch.empty((N, Cout, 32, 32), device=x.device, dtype=torch.float32)
        grid2 = (N, 32, Cout // 16)
        _relu_maxpool_kernel[grid2](
            out, final,
            Cout,
            BM=16,
        )
        return final
