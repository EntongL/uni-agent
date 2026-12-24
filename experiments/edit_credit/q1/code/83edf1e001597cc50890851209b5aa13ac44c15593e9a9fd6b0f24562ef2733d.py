import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, M, N, C, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program handles one (m, n) output position across all C channels.
    # out[m, n] = max_c gelu(relu(x[m, c, n]))
    # X layout: [M, C, N] contiguous.
    pid = tl.program_id(0)
    num_n = N
    m = pid // num_n
    n = pid % num_n
    best = -float('inf')
    for c in range(C):
        base = ((m * C + c) * N + n)
        val = tl.load(X + base)
        val = tl.maximum(val, 0.0)
        # gelu (tanh approximation)
        inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
        g = 0.5 * val * (1.0 + tl.math.tanh(inner))
        best = tl.maximum(best, g)
    tl.store(Out + m * N + n, best)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, C, N = x.shape
        out = torch.empty((M, 1, N), dtype=x.dtype, device=x.device)
        grid = (M * N,)
        _relu_gelu_max_kernel[grid](x, out, M, N, C, BLOCK_M=1, BLOCK_N=1)
        return out
