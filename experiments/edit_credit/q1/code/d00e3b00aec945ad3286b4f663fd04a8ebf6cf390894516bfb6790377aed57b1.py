import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    X, OUT,
    B, C, H, W,
    Kh, Kw,
    stride, padding, dilation,
    OH, OW, L,
    CK,          # C * Kh * Kw
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    total = B * CK * L
    mask = offs < total

    # Decompose flat output index i = n * (CK*L) + ck * L + l
    l = offs % L
    tmp = offs // L
    ck = tmp % CK
    n = tmp // CK

    ow = l % OW
    oh = l // OW

    kj = ck % Kw
    tmp2 = ck // Kw
    ki = tmp2 % Kh
    c = tmp2 // Kh

    # source coords in original (unpadded) space
    sh = oh * stride + ki * dilation - padding
    sw = ow * stride + kj * dilation - padding

    inb = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    # safe coords for gather
    shc = tl.where(inb, sh, 0)
    swc = tl.where(inb, sw, 0)
    cc = tl.where(inb, c, 0)
    nn_ = tl.where(inb, n, 0)

    # x layout: (B, C, H, W) contiguous
    x_stride_n = C * H * W
    x_stride_c = H * W
    x_stride_h = W
    xptr = X + nn_ * x_stride_n + cc * x_stride_c + shc * x_stride_h + swc
    xv = tl.load(xptr, mask=mask & inb, other=0.0)

    # tanh via exp
    ex = tl.exp(2.0 * xv)
    tanh_v = (ex - 1.0) / (ex + 1.0)
    val = tl.where(inb, tanh_v, 0.0)

    # out layout: (B, CK, L) contiguous
    out_stride_n = CK * L
    out_stride_ck = L
    optr = OUT + n * out_stride_n + ck * out_stride_ck + l
    tl.store(optr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ks = self.kernel_size
        if isinstance(ks, (tuple, list)):
            Kh, Kw = int(ks[0]), int(ks[1])
        else:
            Kh = Kw = int(ks)
        st = self.stride
        if isinstance(st, (tuple, list)):
            sh_s, sw_s = int(st[0]), int(st[1])
        else:
            sh_s = sw_s = int(st)
        pd = self.padding
        if isinstance(pd, (tuple, list)):
            ph, pw = int(pd[0]), int(pd[1])
        else:
            ph = pw = int(pd)
        dl = self.dilation
        if isinstance(dl, (tuple, list)):
            dh, dw = int(dl[0]), int(dl[1])
        else:
            dh = dw = int(dl)

        OH = (H + 2 * ph - dh * (Kh - 1) - 1) // sh_s + 1
        OW = (W + 2 * pw - dw * (Kw - 1) - 1) // sw_s + 1
        L = OH * OW
        CK = C * Kh * Kw

        x = x.contiguous()
        out = torch.empty((B, CK, L), device=x.device, dtype=x.dtype)

        total = B * CK * L
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _tanh_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            Kh, Kw,
            sh_s, ph, dh,
            OH, OW, L,
            CK,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
