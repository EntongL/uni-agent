import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, C, H, W, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * C * H * W
    hw_off = tl.arange(0, BLOCK_HW)
    c_off = tl.arange(0, BLOCK_C)
    x = tl.load(base + c_off[:, None] * H * W + hw_off[None, :])
    x = tl.maximum(x, 0.0)
    gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    m = tl.max(gelu, axis=0)
    tl.store(out_ptr + b * H * W + hw_off, m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(H * W)
        _relu_gelu_max_kernel[(B,)](x, out, C, H, W, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
