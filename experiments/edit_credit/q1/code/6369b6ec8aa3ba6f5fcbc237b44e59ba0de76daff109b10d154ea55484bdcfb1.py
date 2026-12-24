import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, C, HW: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * C * HW
    c_off = tl.arange(0, BLOCK)
    hw_off = tl.arange(0, HW)
    x = tl.load(base + c_off[:, None] * HW + hw_off[None, :],
                mask=c_off[:, None] < C, other=0.0)
    x = tl.maximum(x, 0.0)
    gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    m = tl.max(gelu, axis=0)
    tl.store(out_ptr + b * HW + hw_off, m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(C)
        _relu_gelu_max_kernel[(B,)](x, out, C, HW, BLOCK=BLOCK)
        return out
