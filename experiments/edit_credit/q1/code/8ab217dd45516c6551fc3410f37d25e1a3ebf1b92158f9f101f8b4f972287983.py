import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, M, C, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // M
    col = pid % M
    base = X + (row * C + col) * N
    # reduce over C channels
    result = tl.full([BLOCK_N], float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C):
        offs = tl.arange(0, BLOCK_N)
        x = tl.load(base + c * N + offs, mask=offs < N, other=float('-inf'))
        x = tl.maximum(x, 0.0)  # relu
        # gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        result = tl.maximum(result, gelu)
    offs = tl.arange(0, BLOCK_N)
    tl.store(Out + (row * M + col) * 1 + offs, result, mask=offs < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, N, M = x.shape
        out = torch.empty((B, 1, M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (B * M,)
        _relu_gelu_max_kernel[grid](x, out, N, M, C, BLOCK_N=BLOCK_N)
        return out
