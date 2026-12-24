import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, C, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // M
    m = pid % M
    # gather max across channels for this (n, m) tile
    acc = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
    for c in range(C):
        offs_m = m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs_m < N
        x = tl.load(X + ((n * C + c) * N + offs_m) * M, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)  # relu
        # gelu tanh approximation
        inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        g = 0.5 * x * (1.0 + tl.math.tanh(inner))
        acc = tl.maximum(acc, g)
    out_offs = m * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(Out + (n * out_offs), acc, mask=out_offs < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        C = shape[1]
        N = shape[2]
        M = shape[3]
        out = torch.empty((shape[0], 1, N, M), dtype=x.dtype, device=x.device)
        BLOCK_M = 128
        BLOCK_N = 128
        grid = (shape[0] * M, 1, 1)
        _relu_gelu_max_kernel[(grid,)](x, out, N, C, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
