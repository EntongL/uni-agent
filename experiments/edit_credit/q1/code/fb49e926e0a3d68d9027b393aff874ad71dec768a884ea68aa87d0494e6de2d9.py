import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, M, C, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    acc = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
    for c in range(C):
        x = tl.load(X + (row * C + c) * M + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)  # relu
        # gelu tanh approximation
        inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        g = 0.5 * x * (1.0 + tl.math.tanh(inner))
        acc = tl.maximum(acc, g)
    tl.store(Out + row * M + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        C = shape[1]
        N = shape[2]
        M = shape[3]
        flat = x.reshape(shape[0] * N, M)
        out = torch.empty((shape[0] * N * M,), dtype=x.dtype, device=x.device)
        grid = shape[0] * N
        _relu_gelu_max_kernel[(grid,)](flat, out, M, C, BLOCK_M=128)
        return out
