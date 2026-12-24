import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X shape: [B, C, H, W]; N = H*W elements per (b, c)
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * tl.num_programs(1) + c) * N
    x = tl.load(X + base + tl.arange(0, BLOCK))
    x = tl.maximum(x, 0.0)
    # gelu (tanh approximation)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = 0.5 * x * (1.0 + tl.math.tanh(inner))
    tl.store(Out + b * N + tl.arange(0, BLOCK), y)


@triton.jit
def _max_reduce_kernel(Y, Out, C, N, BLOCK: tl.constexpr):
    # Y shape: [B, C, N]; Out shape: [B, 1, N]
    b = tl.program_id(0)
    n = tl.program_id(1)
    m = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    for c in range(C):
        y = tl.load(Y + (b * C + c) * N + n * BLOCK + tl.arange(0, BLOCK))
        m = tl.maximum(m, y)
    tl.store(Out + b * N + n * BLOCK + tl.arange(0, BLOCK), m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        N = H * W
        y = torch.empty((B, C, N), dtype=x.dtype, device=x.device)
        out = torch.empty((B, 1, N), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        _relu_gelu_max_kernel[(B, C)](x, y, N, BLOCK=BLOCK)

        _max_reduce_kernel[(B, N // 128)](y, out, C, N, BLOCK=128)

        return out.reshape(B, 1, H, W)
