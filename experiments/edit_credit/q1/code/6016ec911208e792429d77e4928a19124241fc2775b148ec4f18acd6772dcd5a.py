import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, C, HW, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * C * HW
    out_base = out_ptr + b * HW
    c = 0
    while c < C:
        offs = c * HW + tl.arange(0, BLOCK)
        x = tl.load(base + offs)
        x = tl.maximum(x, 0.0)
        gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        m = tl.max(gelu)
        prev = tl.load(out_base)
        tl.store(out_base, tl.maximum(prev, m))
        c += 1


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.full((B, 1, H, W), float('-inf'), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        _relu_gelu_max_kernel[(B,)](x, out, C, HW, BLOCK=BLOCK)
        return out
