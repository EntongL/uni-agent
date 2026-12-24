import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    idx = base + tl.arange(0, HW)
    vals = tl.load(x_ptr + idx)
    hs = tl.minimum(tl.maximum(vals * 0.2 + 0.5, 0.0), 1.0)
    result = tl.sum(hs) / HW
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, device=x.device, dtype=x.dtype)
        HW = H * W
        _hardsigmoid_mean_kernel[(B * C,)](x, out, HW)
        return out
