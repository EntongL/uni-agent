import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(x1_ptr, x2_ptr, out_ptr, B, C1, HW, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    if c < C1:
        src = x1_ptr
        sc = c
    else:
        src = x2_ptr
        sc = c - C1
    base = sc * HW
    obase = c * HW
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < HW
        for b in range(0, B):
            v = tl.load(src + base + b * HW + offs, mask=mask, other=0.0)
            tl.store(out_ptr + obase + b * HW + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        C12 = C1 + C2
        HW = H * W
        out = torch.empty((B, C12, H, W), device=x1.device, dtype=x1.dtype)
        grid = (C12,)
        _copy_kernel[grid](x1, x2, out, B, C1, HW, BLOCK=256, num_warps=4)
        return out
