import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                   Hp, Wp, OH, OW,
                   kH, kW, pad, sH, sW,
                   K,
                   BK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BK + tl.arange(0, BK)

    o = offs % (OH * OW)
    oh = o // OW
    ow = o % OW
    t = offs // (OH * OW)
    kh = t // (kW * OW)
    t2 = t % (kW * OW)
    kw = t2 // OW
    c = t2 - kw * OW
    b = offs // (K * OH * OW)

    row = (kh * sH + pad) * Wp + (kw * sW + pad) + ow
    in_off = b * (K * Hp * Wp) + c * (Hp * Wp) + row
    val = tl.load(x_ptr + in_off, other=0.0)

    out_off = b * (K * OH * OW) + c * (kH * kW * OW) + (kh * kW + kw) * OW + ow
    tl.store(out_ptr + out_off, val)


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

        BK = 1024
        grid = (triton.cdiv(B * K * OH * OW, BK),)
        _unfold_kernel[grid](
            input_tensor, out,
            Hp, Wp, OH, OW, kH, kW, pad, sH, sW, K,
            BK=BK,
        )
        return out
