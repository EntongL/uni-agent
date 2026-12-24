import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_prelu_normalize_kernel(x_ptr, weight_ptr, out_ptr,
                                  B, C, HW,
                                  BLK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.num_programs(0)
    total = B * HW
    w = tl.load(weight_ptr)
    for row in range(pid, total, n):
        hw = row % HW
        b = (row // HW) % B
        base = b * C * HW + hw
        acc = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)
        for c0 in range(0, C, BLK):
            c = c0 + tl.arange(0, BLK)
            m = c < C
            ptr = x_ptr + base + c * HW
            v = tl.load(ptr, mask=m, other=0.0)
            v = tl.where(v >= 0, v, w * v)
            tl.store(out_ptr + base + c * HW, v, mask=m)
            acc += v * v
        norm = tl.sqrt(tl.sum(acc))
        inv = 1.0 / norm
        for c0 in range(0, C, BLK):
            c = c0 + tl.arange(0, BLK)
            m = c < C
            ptr = out_ptr + base + c * HW
            v = tl.load(ptr, mask=m, other=0.0)
            tl.store(ptr, v * inv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        _fused_prelu_normalize_kernel[(256,)](
            x, self.weight, out, B, C, HW, BLK=16)
        return out
