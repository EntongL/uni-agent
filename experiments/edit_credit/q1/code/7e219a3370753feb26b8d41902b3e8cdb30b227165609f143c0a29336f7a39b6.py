import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                   C, Hp, Wp, K, OH, OW,
                   kH, kW, pad, sH, sW,
                   OUT_PER_C, OUT_PER_H,
                   BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // OUT_PER_C
    rem = pid % OUT_PER_C
    kh = rem // (kW * OW)
    rem = rem % (kW * OW)
    kw = rem // OW
    ow = rem % OW

    out_off = pid * K + tl.arange(0, BLOCK_K)
    in_off = (c * Hp * Wp) + (kh * sH + pad) * Wp + (kw * sW + pad) + ow
    val = tl.load(x_ptr + in_off)
    tl.store(out_ptr + out_off, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        # Reference: x = torch.arange(start, end, step); x = F.unfold(...); return x
        # The arange line is overwritten, so the returned tensor is F.unfold(input_tensor).
        B, C, H, W = input_tensor.shape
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
        OUT_PER_C = kH * kW * OW
        OUT_PER_H = kH * kW * OW * K

        out = torch.empty((B * K, OH * OW), dtype=input_tensor.dtype,
                          device=input_tensor.device)
        BLOCK_K = 1024
        if K % BLOCK_K != 0:
            BLOCK_K = 128
            while K % BLOCK_K != 0:
                BLOCK_K *= 2
            if BLOCK_K < K:
                BLOCK_K = K

        grid = (B * C * kH * kW * OW,)
        _unfold_kernel[grid](
            input_tensor, out,
            C, Hp, Wp, K, OH, OW, kH, kW, pad, sH, sW,
            OUT_PER_C, OUT_PER_H,
            BLOCK_K=BLOCK_K,
        )
        return out
