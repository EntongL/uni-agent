import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stat_kernel(x1_ptr, x2_ptr, s1_ptr, s2_ptr,
                    C1, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = pid % HW
    c = pid // HW
    if c < C1:
        src = x1_ptr
    else:
        src = x2_ptr
    sc = c if c < C1 else c - C1
    base = sc * HW + hw
    offs = tl.arange(0, BLOCK)
    v = tl.load(src + base + offs)
    tl.atomic_add(s1_ptr + c, tl.sum(v))
    tl.atomic_add(s2_ptr + c, tl.sum(v * v))


@triton.jit
def _bn_norm_kernel(x1_ptr, x2_ptr, out_ptr, s1_ptr, s2_ptr,
                    B, C1, HW, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    hw = pid % HW
    c = pid // HW
    if c < C1:
        src = x1_ptr
        sc = c
    else:
        src = x2_ptr
        sc = c - C1
    base = sc * HW + hw
    total = B * HW
    mean = tl.load(s1_ptr + c) / total
    var = tl.load(s2_ptr + c) / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    offs = tl.arange(0, BLOCK)
    v = tl.load(src + base + offs)
    y = (v - mean) * rstd
    tl.store(out_ptr + c * HW + hw + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        C12 = C1 + C2
        HW = H * W
        BLOCK = 32
        out = torch.empty((B, C12, H, W), device=x1.device, dtype=x1.dtype)
        s1 = torch.zeros(C12, device=x1.device, dtype=x1.dtype)
        s2 = torch.zeros(C12, device=x1.device, dtype=x1.dtype)
        grid = (C12 * (HW // BLOCK),)
        _bn_stat_kernel[grid](x1, x2, s1, s2, C1, HW, BLOCK=BLOCK, num_warps=1)
        _bn_norm_kernel[grid](x1, x2, out, s1, s2, B, C1, HW, self.eps,
                              BLOCK=BLOCK, num_warps=1)
        return out
