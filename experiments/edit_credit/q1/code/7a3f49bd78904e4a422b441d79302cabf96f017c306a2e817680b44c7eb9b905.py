import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(out_ptr, OH, OW, kH, kW, C, K,
                  BK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BK + tl.arange(0, BK)

    b = offs // (K * OH * OW)
    r = offs % (K * OH * OW)

    kh = r // (kW * C * OW)
    t1 = r - kh * (kW * C * OW)
    kw = t1 // (C * OW)
    t2 = t1 - kw * (C * OW)
    c = t2 // OW
    ow = t2 - c * OW

    val = b * 1e6 + kh * 1e4 + kw * 1e3 + c * 1e2 + ow
    tl.store(out_ptr + offs, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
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

        out = torch.empty((B * K, OH * OW), dtype=torch.float32,
                          device=input_tensor.device)
        BK = 1024
        grid = (triton.cdiv(B * K * OH * OW, BK),)
        _probe_kernel[grid](out, OH, OW, kH, kW, C, K, BK=BK)
        return out
