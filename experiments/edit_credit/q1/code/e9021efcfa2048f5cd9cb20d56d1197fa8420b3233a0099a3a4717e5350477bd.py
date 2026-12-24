import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                   C, Hp, Wp, OH, OW,
                   kH, kW, pad, sH, sW,
                   K,
                   BC: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // OW
    ow = pid % OW

    cb = tl.arange(0, BC)
    kk = tl.arange(0, BK)
    kHm = (kH * kW) // BK
    kh = kk // kHm
    kw = kk % kHm
    cm = (C + BC - 1) // BC
    cc = cb // cm
    cb_in = cb % cm

    c = cc * cm + cb_in
    cmask = c < C

    row = (kh * sH + pad) * Wp + (kw * sW + pad) + ow
    in_off = b * C * Hp * Wp + c[None, :] * (Hp * Wp) + row[:, None]
    val = tl.load(x_ptr + in_off, mask=cmask[None, :], other=0.0)

    out_off = b * (K * OH * OW) + c[:, None] * (kH * kW * OW) + \
        (kh * kW + kw)[:, None] * OW + ow
    tl.store(out_ptr + out_off, val, mask=cmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, C: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.C = C

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        # Reference returns F.unfold(input_tensor, ...); the preceding
        # x = torch.arange(...) line is overwritten.  Implement unfold (im2col).
        B, C, H, W = input_tensor.shape
        C = int(C)
        kH = self.kernel_size
        kW = self.kernel_size
        pad = self.padding
        sH = self.stride
        sW = self.stride
        Hp = H + 2 * pad
        Wp = W + 2 * pad
        OH = (Hp - kH) // sH + 1
        OW = (Wp - kW) // sW + 1
        K = C * kH * kW

        out = torch.empty((B * K, OH * OW), dtype=input_tensor.dtype,
                          device=input_tensor.device)

        BK = max(16, kH * kW)
        BC = 64
        while C % BC != 0:
            BC = BC // 2
        if BC < 16:
            BC = 16

        grid = (B * OW,)
        _unfold_kernel[grid](
            input_tensor, out,
            C, Hp, Wp, OH, OW, kH, kW, pad, sH, sW, K,
            BC=BC, BK=BK,
        )
        return out
