import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_gelu_kernel(OUT, M, N,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    # Elementwise activation y = gelu(tanh(x)) applied in-place to OUT.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask).to(tl.float32)
    t = tl.math.tanh(x)
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
    tl.store(ptrs, gelu.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        if bias is not None:
            y = F.linear(x, weight, bias)
        else:
            y = F.linear(x, weight)

        M, N = y.shape
        BLOCK_M = 64
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tanh_gelu_kernel[grid](y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
