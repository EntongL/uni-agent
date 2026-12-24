import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, HW, BLOCK):
        idx = base + i + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + idx).to(tl.float32)
        hs = tl.minimum(tl.maximum(vals * 0.2 + 0.5, 0.0), 1.0)
        total += hs
    result = tl.sum(total) / HW
    tl.store(out_ptr + pid, result.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, device=x.device, dtype=x.dtype)
        HW = H * W
        _hardsigmoid_mean_kernel[(B * C,)](x, out, HW, BLOCK=128)
        return out
