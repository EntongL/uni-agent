import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, HW,
                           BLOCK_HW: tl.constexpr):
    p = tl.program_id(0)
    base = X + p
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in range(C):
        x = tl.load(base + c * HW, dtype=tl.float32)
        x = tl.maximum(x, 0.0)
        # gelu (tanh approximation)
        inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        g = 0.5 * x * (1.0 + tl.math.tanh(inner))
        acc = tl.maximum(acc, g)
    tl.store(Out + p, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B * HW,), device=x.device, dtype=x.dtype)
        grid = (B * HW,)
        _relu_gelu_max_kernel[grid](
            x, out, C, HW,
            BLOCK_HW=1,
            num_warps=1,
        )
        return out
