import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * C * (T * BLOCK)
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        for t in tl.static_range(T):
            x = tl.load(base + (c * T + t) * BLOCK + tl.arange(0, BLOCK))
            x = tl.maximum(x, 0.0)
            gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
            acc = tl.maximum(acc, tl.max(gelu))
    tl.store(out_ptr + b * (T * BLOCK) + tl.arange(0, BLOCK), acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        T = HW // BLOCK
        _relu_gelu_max_kernel[(B,)](x, out, BLOCK=BLOCK, C=C, T=T, num_stages=1)
        return out
