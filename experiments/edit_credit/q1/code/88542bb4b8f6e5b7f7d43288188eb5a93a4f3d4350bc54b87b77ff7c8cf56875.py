import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    A, W, B, C,
    M, N, K,
    BK: tl.constexpr,
):
    # A: [M, K], W: [N, K] (row-major, W[n, k]), bias: [N]
    # C[m, n] = sum_k A[m, k] * W[n, k] + B[n]
    # Per-output fp32 dot product (no tl.dot, no large intermediate).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n + tl.arange(0, 1)

    a_base = A + pid_m * K
    w_base = W + offs_n * K

    acc = tl.zeros((1,), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(a_base + offs_k)              # [BK]
        w = tl.load(w_base + offs_k[None, :])     # [1, BK]
        acc += tl.sum(a[None, :] * w, axis=1)     # [1]

    bias = tl.load(B + offs_n)                    # [1]
    acc = acc + bias

    tl.store(C + pid_m * N + offs_n, acc.to(C.dtype.element_ty))


def _linear(x, weight, bias, BK=64, num_warps=4, num_stages=2):
    M, K = x.shape
    N = weight.shape[0]
    C = torch.empty((M, N), device=x.device, dtype=x.dtype)
    _linear_kernel[(M, N)](
        x, weight, bias, C,
        M, N, K,
        BK=BK,
        num_warps=num_warps, num_stages=num_stages,
    )
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = _linear(x, self.weight1, self.bias1)
        x = _linear(x, self.weight2, self.bias2)
        return x
