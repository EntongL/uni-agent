import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, H, W,
                           BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = X + b * C * H * W
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in range(C):
        for hw_start in range(0, H * W, BLOCK_HW):
            offs = hw_start + tl.arange(0, BLOCK_HW)
            mask = offs < H * W
            x = tl.load(base + c * H * W + offs, mask=mask, other=0.0)
            x = tl.maximum(x, 0.0)
            # gelu (tanh approximation)
            inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
            g = 0.5 * x * (1.0 + tl.math.tanh(inner))
            acc = tl.maximum(acc, tl.max(g))
    tl.store(Out + b * tl.arange(0, 1), acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, 1), device=x.device, dtype=x.dtype)
        BLOCK_HW = 1024
        grid = (B,)
        _relu_gelu_max_kernel[grid](
            x, out, C, H, W,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
