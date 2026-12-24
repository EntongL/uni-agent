import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_silu_pad_kernel(
    X, W, B, OUT,
    N, H, Wd,
    OH, OW,
    PH, PW,
    OC,
    pad_h, pad_w,
    C: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // OC
    pid_oc = pid_nc % OC

    oh_start = pid_oh * BLOCK_OH
    ow_start = pid_ow * BLOCK_OW

    oh_off = tl.arange(0, BLOCK_OH)
    ow_off = tl.arange(0, BLOCK_OW)

    acc = tl.zeros((BLOCK_OH, BLOCK_OW), dtype=X.dtype.element_ty)

    for ic in tl.static_range(C):
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                in_h = oh_start + oh_off + kh - pad_h
                in_w = ow_start + ow_off + kw - pad_w

                mask_h = (in_h >= 0) & (in_h < H)
                mask_w = (in_w >= 0) & (in_w < Wd)
                mask2d = mask_h[:, None] & mask_w[None, :]

                w_val = tl.load(W + (pid_oc * C + ic) * KH * KW + kh * KW + kw)

                x_ptrs = X + (pid_n * C + ic) * H * Wd + in_h[:, None] * Wd + in_w[None, :]
                x_val = tl.load(x_ptrs, mask=mask2d, other=0.0)
                acc += w_val * x_val

    bias_val = tl.load(B + pid_oc)
    acc += bias_val

    # SiLU: x * sigmoid(x)
    acc = acc * tl.sigmoid(acc)

    # Store into padded output (offset by +1 for the constant padding)
    out_h = oh_start + oh_off + 1
    out_w = ow_start + ow_off + 1
    out_ptrs = OUT + (pid_n * OC + pid_oc) * PH * PW + out_h[:, None] * PW + out_w[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.silu = nn.SiLU()
        self.pad_val = 0
        self._in_channels = in_channels
        self._out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self._KH = kernel_size[0]
            self._KW = kernel_size[1]
        else:
            self._KH = kernel_size
            self._KW = kernel_size
        if isinstance(padding, tuple):
            self._pad_h = padding[0]
            self._pad_w = padding[1]
        else:
            self._pad_h = padding
            self._pad_w = padding

    def forward(self, x):
        N, C, H, Wd = x.shape
        OC = self._out_channels
        KH, KW = self._KH, self._KW
        pad_h, pad_w = self._pad_h, self._pad_w

        OH = (H + 2 * pad_h - KH) // 1 + 1
        OW = (Wd + 2 * pad_w - KW) // 1 + 1
        PH = OH + 2
        PW = OW + 2

        x_dev = x.device
        W_flat = self.conv2d.weight.contiguous()
        B_flat = self.conv2d.bias.contiguous()

        OUT = torch.zeros(N, OC, PH, PW, device=x_dev, dtype=x.dtype)

        BLOCK_OH = 32
        BLOCK_OW = 64

        num_oh_blocks = triton.cdiv(OH, BLOCK_OH)
        num_ow_blocks = triton.cdiv(OW, BLOCK_OW)

        grid = (N * OC, num_oh_blocks, num_ow_blocks)

        _conv_silu_pad_kernel[grid](
            x, W_flat, B_flat, OUT,
            N, H, Wd,
            OH, OW,
            PH, PW,
            OC,
            pad_h, pad_w,
            C=C,
            KH=KH,
            KW=KW,
            BLOCK_OH=BLOCK_OH,
            BLOCK_OW=BLOCK_OW,
        )

        return OUT
