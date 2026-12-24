import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    A, W, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # A: [M, K], W: [N, K] (row-major, W[n, k]), bias: [N]
    # C[m, n] = sum_k A[m, k] * W[n, k] + B[n]
    # fp32 outer-product accumulation over K-tiles (tl.dot is unreliable on
    # this NPU for small GEMMs; elementwise multiply + fp32 reduce is exact).
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]   # [BM, BK]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]   # [BN, BK]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)                              # [BM, BK] fp32
        w = tl.load(w_ptrs)                              # [BN, BK] fp32
        prod = a[:, :, None] * w[None, :, :]             # [BM, BK, BN] fp32
        acc += tl.sum(prod, axis=1)                      # fp32 partial dot
        a_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


def _linear(x, weight, bias, BM=16, BN=16, BK=32, GROUP_M=8, num_warps=4, num_stages=2):
    M, K = x.shape
    N = weight.shape[0]
    C = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _linear_kernel[grid](
        x, weight, bias, C,
        M, N, K,
        BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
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
